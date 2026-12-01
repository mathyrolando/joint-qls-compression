#!/usr/bin/env python3
"""
¿La Fisher estructurada de K-FAC, tr(A E H E^T) con A = E[g g^T] y H = E[x x^T], aproxima la Fisher exacta por token
sum_t (g_t^T E x_t)^2 / T mejor que la cota H_w = sum_t ||g_t||^2 x_t x_t^T (lo que optimizan GPTQ, ADMM-H y el tubo)?

Por matriz de los bloques elegidos (OPT-125M, sin cascada, H_w por token, calibración de 128 secuencias, semilla 42):
  errores candidatos E: base (tubo + ADMM-H), altH (alternancia en H_w, 3 rondas), alt1 (1 ronda), y proyecciones
  de base que quitan las k direcciones principales de A (E_perp_k = (I - U_k U_k^T) E, k = 1, 4, 16) o dejan solo
  las 16 primeras (E_par_16). Las proyecciones cambian la Fisher exacta sin cambiar casi la cota H_w.
  A y H se estiman con 32 secuencias (muestra "train"); la Fisher exacta se mide en otras 32 (muestra "test") y
  también en train, para ver la variación entre muestras.
Da por candidato: exacta test, exacta train, K-FAC, H_w, y por matriz la correlación (Pearson y Spearman) de cada
predicción con la exacta de test a través de los candidatos, y la fracción de la Fisher exacta en el espacio de las
16 direcciones principales de A.

Predicción escrita antes de correr: H_w sobreestima la exacta por un factor grande (10 a 100) y casi constante entre
candidatos de la misma matriz, así que no distingue E_perp de base; K-FAC queda dentro de un factor 2 de la exacta y
sigue el orden de los candidatos (Spearman > 0.8 en la mayoría); más de la mitad de la Fisher de base vive en las 16
direcciones principales de A.

Uso (desde la raíz del repositorio):  python kfac_check.py [--blocks 0 4 8] [--nseq 32] [--tag x]
"""
from __future__ import annotations
import argparse
import copy
import json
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
KS = (1, 4, 16)


def stats(tok):
    X, G = tok["X"], tok["G"]
    T = X.shape[0]
    A = torch.zeros(G.shape[1], G.shape[1], device=X.device, dtype=torch.float64)
    H = torch.zeros(X.shape[1], X.shape[1], device=X.device, dtype=torch.float64)
    Hw = torch.zeros_like(H)
    for c0 in range(0, T, 4096):
        Xc, Gc = X[c0:c0 + 4096].double(), G[c0:c0 + 4096].double()
        A += Gc.t() @ Gc
        H += Xc.t() @ Xc
        Hw += (Xc * Gc.pow(2).sum(1, keepdim=True)).t() @ Xc
    return A / T, H / T, Hw / T


def rank_corr(a, b):
    ra = torch.argsort(torch.argsort(torch.tensor(a))).double()
    rb = torch.argsort(torch.argsort(torch.tensor(b))).double()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


def corr(a, b):
    return float(torch.corrcoef(torch.stack([torch.tensor(a).double(), torch.tensor(b).double()]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", type=int, default=[0, 4, 8])
    ap.add_argument("--nseq", type=int, default=32)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out_path = RESULTS / f"kfac_check{args.tag}.json"
    cfg = {k: v for k, v in TUBE.items() if k != "mode"}
    cfg = dict(cfg, rank=cfg.pop("r"), quantizer="admm_h", grid="search")

    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=NSAMPLES, seed=SEED, model="facebook/opt-125m")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, NSAMPLES, dev, seed=SEED)
    model = get_opt("facebook/opt-125m").to(dev)
    model.config.use_cache = False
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
                targets = [(li, n) for n in subset]
                Btr = cross_layer_B(ref, ref_lins, ref_W0, {}, targets, dataloader[:args.nseq], dev, SEED + 21,
                                    model.seqlen, tokens=True)
                Bte = cross_layer_B(ref, ref_lins, ref_W0, {}, targets, dataloader[args.nseq:2 * args.nseq], dev,
                                    SEED + 22, model.seqlen, tokens=True)
                for name, eng in engines.items():
                    tr_ = {k: Btr[(li, name)][k] for k in ("X", "G")}
                    te_ = {k: Bte[(li, name)][k] for k in ("X", "G")}
                    tr_["A"] = torch.zeros(tr_["X"].shape[0], device=dev)
                    te_["A"] = torch.zeros(te_["X"].shape[0], device=dev)
                    A, H, Hw = stats(tr_)
                    evals, U = torch.linalg.eigh(A)
                    U = U[:, torch.argsort(evals, descending=True)].float()
                    W = eng.W_orig.clone()
                    cands = {}
                    for tag, extra in (("base", {}), ("altH", {"alt_rounds": 3}), ("alt1", {"alt_rounds": 1})):
                        torch.manual_seed(SEED)
                        r = tube_compress(eng, **cfg, **extra)
                        cands[tag] = r["W_approx"].to(W) - W
                    E0 = cands["base"]
                    for k in KS:
                        P = U[:, :k] @ U[:, :k].t()
                        cands[f"perp_{k}"] = E0 - P @ E0
                    P16 = U[:, :16] @ U[:, :16].t()
                    cands["par_16"] = P16 @ E0
                    rec = {"layer": li, "matrix": name, "m": int(W.shape[0]), "n": int(W.shape[1]),
                           "A_top16_frac": float(evals.sort(descending=True).values[:16].sum() / evals.sum()),
                           "cands": {}}
                    for tag, E in cands.items():
                        Ed = E.double()
                        rec["cands"][tag] = {
                            "exact_test": fisher_obj(E, te_), "exact_train": fisher_obj(E, tr_),
                            "kfac": float((A @ Ed @ H @ Ed.t()).trace()),
                            "hw": float((Ed @ Hw @ Ed.t()).trace()),
                        }
                    ex = [rec["cands"][t]["exact_test"] for t in cands]
                    for pred in ("kfac", "hw", "exact_train"):
                        pr = [rec["cands"][t][pred] for t in cands]
                        rec[f"pearson_{pred}"] = corr(pr, ex)
                        rec[f"spearman_{pred}"] = rank_corr(pr, ex)
                        rec[f"ratio_base_{pred}"] = rec["cands"]["base"][pred] / rec["cands"]["base"]["exact_test"]
                    rec["fisher_in_top16"] = 1 - rec["cands"]["perp_16"]["exact_test"] / rec["cands"]["base"]["exact_test"]
                    rows.append(rec)
                    print(li, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if k != "cands"},
                          flush=True)
                    print("   ", {t: {k: f"{v:.3e}" for k, v in c.items()} for t, c in rec["cands"].items()}, flush=True)
                del engines, Btr, Bte
                torch.cuda.empty_cache()
            for j in range(NSAMPLES):
                inps[j] = blk(inps[j].unsqueeze(0), attention_mask=mask)[0]

    def med(key):
        return float(torch.tensor([r[key] for r in rows]).median())

    summary = {"n": len(rows), **{k: med(k) for k in ("pearson_kfac", "pearson_hw", "pearson_exact_train", "spearman_kfac",
                                                       "spearman_hw", "spearman_exact_train", "ratio_base_kfac",
                                                       "ratio_base_hw", "ratio_base_exact_train", "fisher_in_top16",
                                                       "A_top16_frac")}}
    out_path.write_text(json.dumps({"model": "facebook/opt-125m", "nsamples": NSAMPLES, "seed": SEED, "blocks": args.blocks,
                                    "nseq": args.nseq, "ks": KS, "tube": TUBE, "summary": summary, "per_matrix": rows,
                                    "git": GIT}, indent=2))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
