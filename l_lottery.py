#!/usr/bin/env python3
"""
¿Cuánto cambia el daño de una matriz comprimida ante una perturbación mínima de W, y de qué componente depende?

Antecedente (nondet_check.py): en GPU sin modo determinista la optimización de L del tubo llegaba a L distintas entre
corridas idénticas (objetivo de Q 7-19% distinto) con casi el mismo error funcional, y la PPL en cascada variaba con
desvío 0.25. Q sola y solo S repetían bit a bit, pero repetir no es ser estable: falta saber si Q sola es igual de
sensible cuando algo la perturba. Acá, con modo determinista, cada realización k comprime W (1 + eps z_k) con
eps = 1e-5 (z_k gaussiano, semilla k; k = 0 es W sin perturbar) y se mide contra la W original, por matriz y sin
cascada (H_w del modelo sin comprimir, bloques elegidos):
  loss     pérdida final del modelo del tubo (ancho + recorte), lo que el tubo cree que minimizó;
  herr     error funcional tr(E H_w E^T) / m de la matriz final;
  f_tr     Fisher exacta por token sum_t (g_t^T E x_t)^2 / T en 32 secuencias;
  f_te     idem en otras 32 secuencias (si la variación entre realizaciones es real, f_tr y f_te se mueven juntas);
  dW, dT   distancia relativa de la matriz final y del objetivo de Q a los de k = 0.
Variantes: q_only (r = 0, rho = 0: solo ADMM-H), s_only (r = 0) y full (tubo completo).

Predicción escrita antes de correr:
  1. q_only y s_only son estables: dW < 2% y cv de f_te < 2% (el redondeo solo cambia en pesos al borde de una celda).
  2. full no: dT entre 5% y 20% como sin modo determinista, cv de herr < 2% pero cv de f_te >= 5% en la mediana, y
     f_tr y f_te correlacionan entre realizaciones (> 0.8): L distintas con igual pérdida del tubo dañan distinto.
  3. La pérdida del tubo de full varía menos de 1% entre realizaciones (valle plano), no es falta de convergencia.
Si 1 falla (q_only tan sensible como full), el ruido es del redondeo y no de L, y Q sola tiene el mismo ruido entre
semillas aunque repita bit a bit. Si 3 falla, el arreglo es de optimización (más pasos), no de objetivo.

Uso (desde la raíz del repositorio):  python l_lottery.py [--blocks 0 4 8] [--k 6] [--eps 1e-5] [--tag x]
"""
from __future__ import annotations
import argparse
import copy
import json
import statistics as st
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
VARIANTS = {"q_only": {"rank": 0, "sparsity": 0.0}, "s_only": {"rank": 0}, "full": {}}


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / a.double().norm().clamp(min=1e-30))


def cv(v):
    return st.pstdev(v) / abs(st.mean(v)) if st.mean(v) else 0.0


def corr(a, b):
    if st.pstdev(a) == 0 or st.pstdev(b) == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack([torch.tensor(a).double(), torch.tensor(b).double()]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", type=int, default=[0, 4, 8])
    ap.add_argument("--k", type=int, default=6, help="realizaciones por variante (la 0 es W sin perturbar)")
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--nseq", type=int, default=32)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out_path = RESULTS / f"l_lottery{args.tag}.json"
    cfg = {k: v for k, v in TUBE.items() if k != "mode"}
    cfg = dict(cfg, rank=cfg.pop("r"), quantizer="admm_h", grid="search", return_internals=True)

    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=NSAMPLES, seed=SEED, model="facebook/opt-125m")
    dev = torch.device("cuda")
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
                    W0 = eng.W_orig.clone()
                    sd = W0.std()
                    rec = {"layer": li, "matrix": name, "variants": {}}
                    for vname, extra in VARIANTS.items():
                        runs, first = [], None
                        for k in range(args.k):
                            if k == 0:
                                eng.W_orig = W0.clone()
                            else:
                                gen = torch.Generator(device=dev).manual_seed(1000 + k)
                                eng.W_orig = W0 + args.eps * sd * torch.randn(W0.shape, generator=gen, device=dev)
                            set_seed(SEED)
                            r = tube_compress(eng, **dict(cfg, **extra))
                            eng.W_orig = W0.clone()
                            Wa, tgt = r["W_approx"].to(W0), r["internals"]["target"].to(W0)
                            if first is None:
                                first = (Wa.clone(), tgt.clone())
                            E = Wa - W0
                            runs.append({"loss": float(r["model_history"][-1]),
                                         "herr": float(eng.evaluate_functional_error(Wa)),
                                         "f_tr": fisher_obj(E, tr_), "f_te": fisher_obj(E, te_),
                                         "dW": rel(first[0], Wa), "dT": rel(first[1], tgt), "bits": r["bits"]})
                        v = {q: [x[q] for x in runs] for q in runs[0]}
                        v["cv"] = {q: cv(v[q]) for q in ("loss", "herr", "f_tr", "f_te")}
                        v["corr_tr_te"] = corr(v["f_tr"], v["f_te"])
                        v["corr_herr_te"] = corr(v["herr"], v["f_te"])
                        v["corr_loss_te"] = corr(v["loss"], v["f_te"])
                        rec["variants"][vname] = v
                        print("RES", li, name, vname, {q: round(c, 4) for q, c in v["cv"].items()},
                              "dW", round(max(v["dW"]), 4), "dT", round(max(v["dT"]), 4),
                              "corr_tr_te", round(v["corr_tr_te"], 3), flush=True)
                    rows.append(rec)
                del engines, Btr, Bte
                torch.cuda.empty_cache()
            for j in range(NSAMPLES):
                inps[j] = blk(inps[j].unsqueeze(0), attention_mask=mask)[0]

    summary = {}
    for vname in VARIANTS:
        vs = [r["variants"][vname] for r in rows]
        summary[vname] = {
            **{f"median_cv_{q}": st.median(v["cv"][q] for v in vs) for q in ("loss", "herr", "f_tr", "f_te")},
            "median_max_dW": st.median(max(v["dW"]) for v in vs),
            "median_max_dT": st.median(max(v["dT"]) for v in vs),
            "median_corr_tr_te": st.median(v["corr_tr_te"] for v in vs if v["corr_tr_te"] == v["corr_tr_te"])
            if any(v["corr_tr_te"] == v["corr_tr_te"] for v in vs) else None,
            # Suma sobre matrices por realización: cv de la suma si las matrices varían de forma independiente
            "cv_sum_f_te": cv([sum(v["f_te"][k] for v in vs) for k in range(args.k)]),
            "cv_sum_herr": cv([sum(v["herr"][k] for v in vs) for k in range(args.k)]),
        }
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)
    out_path.write_text(json.dumps({"git": GIT, "model": "facebook/opt-125m", "seed": SEED, "blocks": args.blocks,
                                    "k": args.k, "eps": args.eps, "nseq": args.nseq, "tube": TUBE,
                                    "summary": summary, "per_matrix": rows}, indent=1))


if __name__ == "__main__":
    main()
