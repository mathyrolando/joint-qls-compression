#!/usr/bin/env python3
"""
Ablación de la alternancia con Fisher por token (alternate.py) por matriz, sin cascada, en OPT-125M
(H_w por token como en la cascada, calibración de 128 secuencias, muestra Fisher de 32 secuencias del modelo
original con A_t = 0, semilla 42).

Por matriz de los bloques elegidos compara:
  base      tubo + ADMM-H con búsqueda de alpha (lo que corre hoy),
  altH      base + alternancia en H_w (escala y cero, S, K), `--rounds` rondas,
  f_both    alternancia con Fisher por token en escala y en S (alt3f de la cascada),
  f_scale   Fisher por token solo en la escala (S en H_w),
  f_sparse  Fisher por token solo en S (escala en H_w).
Para cada variante da el error funcional D, la Fisher por token sobre toda la muestra, sobre el último cuarto
(los tokens que el ridge usa para elegir lambda, sesgada a favor) y sobre una muestra separada (otras `--nseq`
secuencias, otra semilla de etiquetas: fisher_test, la cifra que vale), los lambda elegidos, el mejor estado y el tiempo.
`--variants` elige cuáles correr.

Segunda corrida (grilla de lambda 0.1..1000, `--variants base altH f_scale`), predicción: con la grilla extendida el
ridge elige entre 30 y 300 la mayoría de las veces y la Fisher de test de f_scale queda entre 0.93 y 0.97 de base
(menos que la de validación sesgada, 0.93); en q y k la ganancia de test es claramente menor que la de validación.

Predicción escrita antes de correr: la mayor parte de la baja de Fisher viene del paso de escala (f_scale cerca de
f_both, f_sparse cerca de altH); el ridge elige lambda pequeño (<= 1e-2) en fc1 y fc2 (ahí hay margen) y theta0 o
lambda grande en q/k/v (ahí no hay nada que ganar); la trayectoria por ronda no se aplana en 3 rondas en fc2.

Uso (desde la raíz del repositorio):  python alt_fisher_check.py [--blocks 0 4 8] [--rounds 3] [--nseq 32] [--tag x]
"""
from __future__ import annotations
import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from pipeline import get_opt, find_sublayers, cross_layer_B
from engine import BipartiteQuantEngine
from data_loader import get_wikitext2, set_seed
from test_shift import TUBE
from tube import tube_compress
from alternate import fisher_obj
from token_weights import compute_token_weights
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
NSAMPLES, SEED = 128, 42
VARIANTS_ALL = {
    "base": {},
    "altH": {"alt": True, "fisher": False},
    "f_both": {"alt": True, "fisher": True, "steps": ("scale", "sparse")},
    "f_scale": {"alt": True, "fisher": True, "steps": ("scale",)},
    "f_sparse": {"alt": True, "fisher": True, "steps": ("sparse",)},
}
VARIANTS = dict(VARIANTS_ALL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", type=int, default=[0, 4, 8])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--nseq", type=int, default=32, help="secuencias de la muestra Fisher (cross_nseq de la cascada)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS_ALL), choices=list(VARIANTS_ALL))
    args = ap.parse_args()
    VARIANTS.clear()
    VARIANTS.update({k: VARIANTS_ALL[k] for k in args.variants})
    out_path = RESULTS / f"alt_fisher_check{args.tag}.json"
    cfg = {k: v for k, v in TUBE.items() if k != "mode"}
    cfg = dict(cfg, rank=cfg.pop("r"), quantizer="admm_h", grid="search")

    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=NSAMPLES, seed=SEED, model="facebook/opt-125m")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, NSAMPLES, dev, seed=SEED)
    model = get_opt("facebook/opt-125m").to(dev)
    model.config.use_cache = False
    # Copia en float32 para la muestra Fisher (g y x del modelo original), como en la cascada
    ref = copy.deepcopy(model).float().to(dev).eval()
    ref_lins = {(bi, n): l for bi, b in enumerate(ref.model.decoder.layers) for n, l in find_sublayers(b).items()}
    ref_W0 = {k: l.weight.data.clone() for k, l in ref_lins.items()}
    layers = model.model.decoder.layers
    inps = torch.zeros((NSAMPLES, model.seqlen, model.config.hidden_size), dtype=next(model.parameters()).dtype,
                       device=dev)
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
    with torch.no_grad():
        for li, blk in enumerate(layers):
            if li > max(args.blocks):
                break
            if li in args.blocks:
                subset = find_sublayers(blk)
                engines = {name: BipartiteQuantEngine(subset[name]) for name in subset}
                cur = {"j": 0}

                def add_batch(name):
                    def f(_, i, o):
                        x = i[0].data
                        x = x * tokw[(li, name)][cur["j"]].to(x.device, x.dtype).sqrt().reshape(1, -1, 1)
                        engines[name].add_batch(x, o.data)
                    return f
                handles = [subset[n].register_forward_hook(add_batch(n)) for n in subset]
                for j in range(NSAMPLES):
                    cur["j"] = j
                    blk(inps[j].unsqueeze(0), attention_mask=mask)
                for h in handles:
                    h.remove()
                # Muestra por token del modelo original, sin capas comprimidas antes (A_t = 0): brazo "token"
                Bs = cross_layer_B(ref, ref_lins, ref_W0, {}, [(li, n) for n in subset], dataloader[:args.nseq], dev,
                                   SEED + 21, model.seqlen, tokens=True)
                # Muestra separada (otras secuencias, otra semilla de etiquetas) para medir sin el sesgo de elegir lambda
                Bt = cross_layer_B(ref, ref_lins, ref_W0, {}, [(li, n) for n in subset],
                                   dataloader[args.nseq:2 * args.nseq], dev, SEED + 22, model.seqlen, tokens=True)
                for name, eng in engines.items():
                    b_ = Bs[(li, name)]
                    tok = {"X": b_["X"], "G": b_["G"], "A": torch.zeros_like(b_["A"])}
                    n_val = tok["X"].shape[0] - int(round(tok["X"].shape[0] * 0.75 / 2048)) * 2048
                    tok_val = {k: v[-n_val:] for k, v in tok.items()}
                    bt = Bt[(li, name)]
                    tok_test = {"X": bt["X"], "G": bt["G"], "A": torch.zeros_like(bt["A"])}
                    W = eng.W_orig.clone()
                    rec = {"layer": li, "matrix": name, "n_tok": int(tok["X"].shape[0]), "n_tok_val": n_val}
                    for tag, v in VARIANTS.items():
                        extra = {}
                        if v.get("alt"):
                            extra["alt_rounds"] = args.rounds
                            if v["fisher"]:
                                extra["alt_tokens"] = tok
                                extra["alt_fisher_steps"] = v["steps"]
                        torch.manual_seed(SEED)
                        t0 = time.time()
                        r = tube_compress(eng, **cfg, **extra)
                        E = r["W_approx"].to(W) - W
                        rec[f"err_{tag}"] = r["functional_error"]
                        rec[f"fisher_{tag}"] = fisher_obj(E, tok)
                        rec[f"fisher_val_{tag}"] = fisher_obj(E, tok_val)
                        rec[f"fisher_test_{tag}"] = fisher_obj(E, tok_test)
                        rec[f"time_{tag}"] = time.time() - t0
                        if extra:
                            d = r["diagnostics"]
                            rec[f"best_step_{tag}"] = d["alt_best_step"]
                            rec[f"bad_rows_{tag}"] = d["alt_bad_rows"]
                            rec[f"history_{tag}"] = d["alt_history"]
                            rec[f"lams_{tag}"] = [(h["step"], h["lam"], h["val0"], h["val1"])
                                                  for h in d["alt_history"] if "lam" in h]
                    for tag in VARIANTS:
                        rec[f"ratio_err_{tag}"] = rec[f"err_{tag}"] / rec["err_base"]
                        rec[f"ratio_fisher_val_{tag}"] = rec[f"fisher_val_{tag}"] / rec["fisher_val_base"]
                        rec[f"ratio_fisher_test_{tag}"] = rec[f"fisher_test_{tag}"] / rec["fisher_test_base"]
                    rows.append(rec)
                    print(li, name, {k: (round(v_, 4) if isinstance(v_, float) else v_) for k, v_ in rec.items()
                                     if not k.startswith("history") and not k.startswith("lams")}, flush=True)
                    print("   lams:", {k: v_ for k, v_ in rec.items() if k.startswith("lams")}, flush=True)
                    del tok, tok_val, tok_test
                    torch.cuda.empty_cache()
                del engines, Bs, Bt
            for j in range(NSAMPLES):
                inps[j] = blk(inps[j].unsqueeze(0), attention_mask=mask)[0]

    def med(key):
        return float(torch.tensor([r[key] for r in rows]).median())

    summary = {"n": len(rows)}
    for tag in VARIANTS:
        summary[f"median_ratio_err_{tag}"] = med(f"ratio_err_{tag}")
        summary[f"median_ratio_fisher_val_{tag}"] = med(f"ratio_fisher_val_{tag}")
        summary[f"median_ratio_fisher_test_{tag}"] = med(f"ratio_fisher_test_{tag}")
        summary[f"median_time_{tag}"] = med(f"time_{tag}")
    for tag in VARIANTS:
        lam_counts = {}
        for r in rows:
            for step, lam, *_ in r.get(f"lams_{tag}", []):
                lam_counts[f"{step}:{lam}"] = lam_counts.get(f"{step}:{lam}", 0) + 1
        if lam_counts:
            summary[f"lam_counts_{tag}"] = lam_counts
    out_path.write_text(json.dumps({"model": "facebook/opt-125m", "nsamples": NSAMPLES, "seed": SEED, "blocks": args.blocks,
                                    "rounds": args.rounds, "nseq": args.nseq, "tube": TUBE, "summary": summary,
                                    "per_matrix": rows, "git": GIT}, indent=2))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
