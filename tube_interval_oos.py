#!/usr/bin/env python3
"""
¿La ventaja del intervalo del tubo (grid="tube_refit") sobre la búsqueda de alpha de ADMM-H se mantiene fuera de
la muestra de calibración? (OPT-125M, primeros bloques, modelo sin comprimir.)

1. Para cada matriz se corre el tubo con la H de calibración (WikiText-2 train, 128 secuencias, semilla 42) y se
   cuantiza el mismo W - L - S con las dos grillas. El error funcional tr(E H E^T)/m de cada resultado se evalúa con
   tres H: la de calibración (dentro de la muestra), la de WikiText-2 validación y la de C4 validación (fuera).
2. Estabilidad de los pesos de cada método: pivotes p_j (los del tubo) y diag(H) (los de la búsqueda de alpha),
   calculados con dos mitades disjuntas de la calibración (64 + 64 secuencias): correlación de sus logaritmos y
   mediana de |log(p_a / p_b)|.

Todas las H se acumulan con el mismo BipartiteQuantEngine.add_batch (promedio por token), así que son comparables.

Uso (desde la raíz del repositorio):
    python tube_interval_oos.py --wbits 2 --blocks 3
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from pipeline import get_opt, find_sublayers
from engine import BipartiteQuantEngine
from data_loader import get_wikitext2, get_c4, set_seed
from test_shift import get_wikitext2_val
from tube import tube_compress
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
NSAMPLES, N_HELD, SEED = 128, 64, 42
TUBE = dict(rank=16, sparsity=0.0025, groupsize=256, l_bits=3, s_val_bits=4, s_index="rowcount",
            alpha_min=0.70, quantizer="admm_h")


def pivots(H: torch.Tensor, percdamp: float = 0.01) -> torch.Tensor:
    """Igual que tube.py:83-85 (vía engine.get_cholesky): p_j = 1 / U_jj^2, U = chol(H^-1) superior."""
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], device=H.device)
    L_H = torch.linalg.cholesky(H)
    U = torch.linalg.cholesky(torch.cholesky_inverse(L_H), upper=True)
    return torch.diag(U).pow(-2)


def stability(a: torch.Tensor, b: torch.Tensor) -> dict:
    la, lb = a.clamp(min=1e-30).log(), b.clamp(min=1e-30).log()
    return {"corr_log": float(torch.corrcoef(torch.stack([la, lb]))[0, 1]),
            "median_abs_log_ratio": float((la - lb).abs().median())}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wbits", type=int, default=2)
    ap.add_argument("--blocks", type=int, default=3)
    args = ap.parse_args()
    out_path = RESULTS / f"tube_interval_oos_b{args.wbits}_blk{args.blocks}.json"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEED)
    calib, _ = get_wikitext2(nsamples=NSAMPLES, seed=SEED, model="facebook/opt-125m")
    seqlen = 2048
    val_ids = get_wikitext2_val("facebook/opt-125m").input_ids
    c4_ids = get_c4(nsamples=1, seed=0, model="facebook/opt-125m")[1].input_ids
    sets = {
        "calib": [b[0] for b in calib[:NSAMPLES]],
        "wikitext_val": [val_ids[:, i * seqlen:(i + 1) * seqlen] for i in range(N_HELD)],
        "c4_val": [c4_ids[:, i * seqlen:(i + 1) * seqlen] for i in range(N_HELD)],
    }

    model = get_opt("facebook/opt-125m").to(dev)
    model.config.use_cache = False
    layers = model.model.decoder.layers
    dtype = next(model.parameters()).dtype
    inps = {k: torch.zeros((len(v), seqlen, model.config.hidden_size), dtype=dtype, device=dev) for k, v in sets.items()}
    cache = {"set": None, "i": 0, "mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kw):
            inps[cache["set"]][cache["i"]] = inp
            cache["i"] += 1
            cache["mask"] = kw["attention_mask"]
            raise ValueError

    layers[0] = Catcher(layers[0])
    for k, seqs in sets.items():
        cache["set"], cache["i"] = k, 0
        for ids in seqs:
            try:
                model(ids.to(dev))
            except ValueError:
                pass
    layers[0] = layers[0].module
    mask = cache["mask"]

    rows = []
    for li, blk in enumerate(layers):
        if li >= args.blocks:
            break
        subset = find_sublayers(blk)
        # Un motor por (conjunto, matriz); "calib_a" y "calib_b" son las dos mitades de la calibración.
        groups = {"calib": ("calib", 0, NSAMPLES), "calib_a": ("calib", 0, NSAMPLES // 2),
                  "calib_b": ("calib", NSAMPLES // 2, NSAMPLES), "wikitext_val": ("wikitext_val", 0, N_HELD),
                  "c4_val": ("c4_val", 0, N_HELD)}
        engs = {g: {name: BipartiteQuantEngine(subset[name]) for name in subset} for g in groups}
        for g, (src, j0, j1) in groups.items():
            handles = [subset[n].register_forward_hook(
                (lambda e: lambda _, i, o: e.add_batch(i[0].data, o.data))(engs[g][n])) for n in subset]
            for j in range(j0, j1):
                blk(inps[src][j].unsqueeze(0), attention_mask=mask)
            for h in handles:
                h.remove()
        for name in subset:
            eng = engs["calib"][name]
            r = tube_compress(eng, wbits=args.wbits, grid="search", compare_grids=("tube_refit",),
                              return_grid_W=True, **TUBE)
            W = eng.W_orig.float()
            rec = {"layer": li, "matrix": name}
            for g, Wa in r["grid_W"].items():
                E = (Wa - W).float()
                for hs in ("calib", "wikitext_val", "c4_val"):
                    H = engs[hs][name].H
                    rec[f"err_{g}_{hs}"] = float(((E @ H) * E).sum() / E.shape[0])
            Ha, Hb = engs["calib_a"][name].H, engs["calib_b"][name].H
            rec["stab_pivots"] = stability(pivots(Ha), pivots(Hb))
            rec["stab_diagH"] = stability(torch.diag(Ha), torch.diag(Hb))
            rows.append(rec)
            print(li, name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                             if k not in ("layer", "matrix")}, flush=True)
        for k in inps:
            for j in range(inps[k].shape[0]):
                inps[k][j] = blk(inps[k][j].unsqueeze(0), attention_mask=mask)[0]
        del engs

    def med(f):
        v = torch.tensor([f(r) for r in rows])
        return float(v.median())

    summary = {"n": len(rows)}
    for hs in ("calib", "wikitext_val", "c4_val"):
        summary[f"median_ratio_refit_over_search_{hs}"] = med(lambda r: r[f"err_tube_refit_{hs}"] / r[f"err_search_{hs}"])
        summary[f"frac_refit_better_{hs}"] = sum(r[f"err_tube_refit_{hs}"] < r[f"err_search_{hs}"] for r in rows) / len(rows)
    for st in ("stab_pivots", "stab_diagH"):
        summary[f"{st}_median_corr_log"] = med(lambda r: r[st]["corr_log"])
        summary[f"{st}_median_abs_log_ratio"] = med(lambda r: r[st]["median_abs_log_ratio"])
    out_path.write_text(json.dumps({"model": "facebook/opt-125m", "device": str(dev), "wbits": args.wbits,
                                    "blocks": args.blocks, "nsamples_calib": NSAMPLES, "n_heldout": N_HELD,
                                    "seed": SEED, "tube": TUBE, "summary": summary, "per_matrix": rows,
                                    "git": GIT}, indent=2))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
