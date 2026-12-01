#!/usr/bin/env python3
"""
¿El tubo con objetivo de Fisher por token sobreajusta su muestra de tokens?

En single_matrix_kl.py --tube-fisher, f_tube_refit (tubo Fisher + su propio intervalo) salió mucho peor en KL,
sobre todo en v_proj a 4-5 bits. Hipótesis: el término de recorte E_t[(g_t^T C x_t)^2] se estima con 8 secuencias
y una sola etiqueta muestreada por token, y el intervalo (miles de parámetros) aprovecha ese ruido.

Para un subconjunto de matrices, cuantiza con el tubo Fisher (datos IN: secuencias 0-7, etiquetas semilla 44,
M con 64 secuencias, igual que la corrida original) y evalúa el error final E = W_final - W de cada grilla con
  full:  mean_t (g_t^T E x_t)^2          (lo que modela el tubo, con cruces entre filas)
  roww:  mean_t sum_i g_ti^2 (e_i^T x_t)^2  (diagonal en las salidas)
en tres conjuntos de tokens: IN (la muestra del tubo), LBL (mismas secuencias, etiquetas nuevas) y
OOS (secuencias 64-71, etiquetas nuevas). Sobreajuste = f_tube_refit bajo en IN y alto en LBL/OOS.
También guarda model_pred del tubo (su predicción interna, en las mismas unidades que full).

Con --rtn (subconjunto RTN_KEYS, salida tube_fisher_rtn.json): separa el modelo del tubo de lo que hace ADMM-H.
Para el intervalo refit del tubo Fisher compara, en los tokens IN:
  pred_width + pred_clip   (términos del modelo del tubo; clip también con la grilla de cero entero)
  rtn                      (mismo intervalo, redondeo al más cercano, sin redistribuir el error)
  admm                     (ADMM-H con ese intervalo, lo que se usó)
Si rtn ~ pred y admm >> rtn, el problema es la redistribución de ADMM-Q con ese intervalo.

Uso (desde la raíz del repositorio):
    python -u tube_fisher_oos.py [--rtn]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from pipeline import get_opt, find_sublayers
from engine import BipartiteQuantEngine
from data_loader import get_wikitext2, set_seed
from tube import tube_compress
from token_weights import collect_fisher_data
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "tube_fisher_oos.json"
NSAMPLES, SEED, BUDGET = 128, 42, 3.0
TUBE = dict(rank=16, sparsity=0.0025, groupsize=256, l_bits=3, s_val_bits=4, s_index="rowcount",
            alpha_min=0.70, quantizer="admm_h")
KEYS = ([(i, "self_attn.v_proj") for i in range(12)] + [(i, "fc1") for i in (1, 5, 8, 10)]
        + [(3, "self_attn.k_proj"), (11, "self_attn.k_proj"), (5, "self_attn.q_proj"), (5, "fc2")])
GRIDS = ("search", "tube_refit")
RTN_KEYS = [(2, "self_attn.v_proj"), (4, "self_attn.v_proj"), (6, "self_attn.v_proj"), (9, "self_attn.v_proj"),
            (11, "self_attn.k_proj"), (5, "fc1"), (5, "fc2")]


def rtn(T, lo, hi, wbits, groupsize):
    """Redondeo al más cercano con la grilla que arma engine.run_admmq(fixed_interval=...)."""
    maxq = 2 ** wbits - 1
    lo, hi = lo.clamp(max=0), hi.clamp(min=0)
    empty = (hi - lo) <= 0
    lo, hi = torch.where(empty, -torch.ones_like(lo), lo), torch.where(empty, torch.ones_like(hi), hi)
    sc = (hi - lo) / maxq
    z = torch.round(-lo / sc).clamp(0, maxq)
    cols = torch.arange(T.shape[1], device=T.device) // groupsize
    sc, z = sc[:, cols], z[:, cols]
    Q = (torch.clamp(torch.round(T / sc) + z, 0, maxq) - z) * sc
    return Q, -z * sc, (maxq - z) * sc


def measures(E, X, G, chunk=4096):
    full, roww = 0.0, 0.0
    for s in range(0, X.shape[0], chunk):
        x, g = X[s:s + chunk].float(), G[s:s + chunk].float()
        ex = x @ E.t()
        full += float((g * ex).sum(1).pow(2).sum())
        roww += float((g.pow(2) * ex.pow(2)).sum())
    return full / X.shape[0], roww / X.shape[0]


def rtn_record(li, name, wb, r, W0, fd, dev):
    from tube import clip_error
    T = r["internals"]["target"].float()
    X, G, M = fd["X"].to(dev), fd["G"].to(dev), fd["M"].to(dev).float()
    gs = TUBE["groupsize"]
    grp = torch.arange(T.shape[1], device=dev) // gs
    maxq = 2 ** wb - 1
    rec = {"layer": li, "matrix": name, "wbits": wb, "model_pred": r["model_pred"]}
    rec["admm_search"] = measures(W0 - r["grid_W"]["search"].float(), X, G)[0]
    rec["admm_tube_refit"] = measures(W0 - r["grid_W"]["tube_refit"].float(), X, G)[0]
    for iv in ("tube", "tube_refit"):
        lo, hi = (t.float() for t in r["internals"]["intervals"][iv])
        width = float((M * ((hi - lo)[:, grp] / maxq).pow(2)).sum() / 12)
        clip_raw = measures(clip_error(T, lo, hi, grp), X, G)[0]
        Q, lo_e, hi_e = rtn(T, lo, hi, wb, gs)
        clip_int = measures((hi_e - T).clamp(max=0) + (lo_e - T).clamp(min=0), X, G)[0]
        out = (T > hi_e) | (T < lo_e)
        rec[iv] = {"pred_width": width, "pred_clip": clip_raw, "pred_clip_intzero": clip_int,
                   "rtn": measures(T - Q, X, G)[0], "frac_clipped": float(out.float().mean()),
                   "width_over_range": float(((hi - lo) / (T.view(T.shape[0], -1, gs).amax(2)
                                                          - T.view(T.shape[0], -1, gs).amin(2)).clamp(min=1e-12)).mean())}
    return rec


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtn", action="store_true")
    args = ap.parse_args()
    keys_list = RTN_KEYS if args.rtn else KEYS
    out_path = RESULTS / ("tube_fisher_rtn.json" if args.rtn else "tube_fisher_oos.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEED)
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    dataloader, _ = get_wikitext2(nsamples=NSAMPLES, seed=SEED, model="facebook/opt-125m")
    keys = set(keys_list)
    with torch.enable_grad():
        sets = {"IN": collect_fisher_data(dataloader, dev, seed=SEED + 2, keys=keys)}
        if not args.rtn:
            sets.update({"LBL": collect_fisher_data(dataloader, dev, n_m=8, seed=SEED + 7, keys=keys),
                "OOS": collect_fisher_data(dataloader[64:], dev, n_m=8, seed=SEED + 7, keys=keys)})
    print("datos de la Fisher juntados", flush=True)

    model = get_opt("facebook/opt-125m").to(dev)
    model.config.use_cache = False
    layers = model.model.decoder.layers
    inps = torch.zeros((NSAMPLES, model.seqlen, model.config.hidden_size),
                       dtype=next(model.parameters()).dtype, device=dev)
    cache = {"i": 0, "mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kw):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["mask"] = kw["attention_mask"]
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader[:NSAMPLES]:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    mask = cache["mask"]

    rows = []
    for li, blk in enumerate(layers):
        subset = find_sublayers(blk)
        names = [n for n in subset if (li, n) in keys]
        if names:
            engines = {n: BipartiteQuantEngine(subset[n]) for n in names}
            handles = [subset[n].register_forward_hook(
                (lambda name: lambda _, i, o: engines[name].add_batch(i[0].data, o.data))(n)) for n in names]
            for j in range(NSAMPLES):
                blk(inps[j].unsqueeze(0), attention_mask=mask)
            for h in handles:
                h.remove()
            for name, eng in engines.items():
                wb = bit_map[f"{li}.{name}"]
                W0 = eng.W_orig.float().clone()
                r = tube_compress(eng, wbits=wb, grid="search", compare_grids=("tube_refit",), return_grid_W=True,
                                  fisher=sets["IN"][(li, name)], return_internals=args.rtn, **TUBE)
                if args.rtn:
                    rows.append(rtn_record(li, name, wb, r, W0, sets["IN"][(li, name)], dev))
                    print(rows[-1], flush=True)
                    continue
                rec = {"layer": li, "matrix": name, "wbits": wb,
                       "model_pred_tube_refit": r["model_pred"].get("tube_refit"),
                       "model_pred_tube": r["model_pred"].get("tube")}
                for g in GRIDS:
                    E = r["grid_W"][g].float() - W0
                    for sname, d in sets.items():
                        f, rw = measures(E, d[(li, name)]["X"].to(dev), d[(li, name)]["G"].to(dev))
                        rec[f"full_{sname}_{g}"], rec[f"roww_{sname}_{g}"] = f, rw
                rows.append(rec)
                print(li, name, wb, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()
                                     if k.startswith(("full", "model"))}, flush=True)
            del engines
        for j in range(NSAMPLES):
            inps[j] = blk(inps[j].unsqueeze(0), attention_mask=mask)[0]

    if args.rtn:
        out_path.write_text(json.dumps({"model": "facebook/opt-125m", "budget": BUDGET, "seed": SEED, "tube": TUBE,
                                        "rows": rows, "git": GIT}, indent=2))
        return
    summary = {}
    for sname in sets:
        for meas in ("full", "roww"):
            rat = torch.tensor([r[f"{meas}_{sname}_tube_refit"] / max(r[f"{meas}_{sname}_search"], 1e-30)
                                for r in rows])
            summary[f"median_{meas}_{sname}_refit_over_search"] = float(rat.median())
            summary[f"sum_{meas}_{sname}_search"] = sum(r[f"{meas}_{sname}_search"] for r in rows)
            summary[f"sum_{meas}_{sname}_tube_refit"] = sum(r[f"{meas}_{sname}_tube_refit"] for r in rows)
    print(json.dumps(summary, indent=1), flush=True)
    out_path.write_text(json.dumps({"model": "facebook/opt-125m", "budget": BUDGET, "seed": SEED, "tube": TUBE,
                               "keys": [f"{i}.{n}" for i, n in KEYS], "summary": summary, "rows": rows,
                               "git": GIT}, indent=2))


if __name__ == "__main__":
    main()
