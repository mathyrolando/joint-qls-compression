#!/usr/bin/env python3
"""
¿De dónde sale la variación entre corridas idénticas (misma semilla, mismo código)?

La misma referencia (tubo con H_w en orden, 3.0, semilla 42) dio PPL val 34.80 a 35.39 en seis corridas, y el error
funcional de la primera matriz del bloque 0 (entradas idénticas) ya difiere entre corridas. Acá, sobre el bloque 0 de
OPT-125M y dentro de un mismo proceso, se repite cada etapa y se compara bit a bit:
  1. pesos por token (compute_token_weights) dos veces;
  2. H_w de las seis matrices acumulada dos veces con los mismos pesos;
  3. tube_compress `--reps` veces sobre el mismo motor (misma H_w): objetivo de Q (W - L - S, antes del cuantizador)
     y matriz final, para separar la parte del tubo (SVD, Adam) de la del cuantizador (ADMM-H).
Además guarda las huellas (sumas en float64) para comparar entre procesos: correr dos veces con --tag distinto.

Predicción escrita antes de correr: los pesos por token y H_w difieren en el último dígito (acumulación en GPU no
determinista) y el tubo amplifica esa diferencia; con la misma H_w en el mismo proceso, tube_compress repite bit a bit
o casi (cv del error < 0.1%), es decir, la fuente es la calibración y no el optimizador.

Segunda tanda (tras nondet_check_a/_b: la calibración repite bit a bit y la variación nace en tube_compress): el
paso 3 se repite por variante (tubo completo, solo S, solo L, Q sola) para ver qué componente la origina, y --det
activa los algoritmos deterministas de PyTorch. Predicción: Q sola (solo ADMM-H) repite bit a bit o casi; la variación
viene de la optimización con Adam de L y del intervalo (index_add y sus gradientes no son deterministas en GPU);
con --det el tubo completo repite bit a bit dentro del proceso y entre procesos.

Uso (desde la raíz del repositorio):  python nondet_check.py [--reps 3] [--tag _a] [--det]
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
from test_shift import TUBE
from tube import tube_compress
from token_weights import compute_token_weights
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
NSAMPLES, SEED = 128, 42


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / a.double().norm().clamp(min=1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--det", action="store_true",
                    help="torch.use_deterministic_algorithms(True, warn_only=True): los avisos nombran las "
                         "operaciones no deterministas que quedan")
    args = ap.parse_args()
    if args.det:
        torch.use_deterministic_algorithms(True, warn_only=True)
    cfg = {k: v for k, v in TUBE.items() if k != "mode"}
    cfg = dict(cfg, rank=cfg.pop("r"), quantizer="admm_h", grid="search", return_internals=True)
    dev = torch.device("cuda")
    out: dict = {"git": GIT, "seed": SEED, "reps": args.reps, "tube": TUBE}

    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=NSAMPLES, seed=SEED, model="facebook/opt-125m")
    tw = []
    for _ in range(2):
        with torch.enable_grad():
            tw.append(compute_token_weights(dataloader, NSAMPLES, dev, seed=SEED))
    keys0 = [k for k in tw[0] if k[0] == 0]
    out["tokw_rel_diff"] = {f"{k[0]}.{k[1]}": rel(tw[0][k], tw[1][k]) for k in keys0}
    out["tokw_rel_diff_max_all"] = max(rel(tw[0][k], tw[1][k]) for k in tw[0])
    out["tokw_sum"] = {f"{k[0]}.{k[1]}": float(tw[0][k].double().sum()) for k in keys0}
    print("tokw rel diff (bloque 0)", out["tokw_rel_diff"], "max todas", out["tokw_rel_diff_max_all"], flush=True)

    model = get_opt("facebook/opt-125m").to(dev)
    model.config.use_cache = False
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
    out["inps_sum"] = float(inps.double().sum())

    blk = layers[0]
    subset = find_sublayers(blk)
    with torch.no_grad():
        Hs = []
        for rep in range(2):
            engines = {name: BipartiteQuantEngine(subset[name]) for name in subset}
            cur = {"j": 0}

            def add_batch(name):
                def f(_, i, o):
                    x = i[0].data
                    x = x * tw[0][(0, name)][cur["j"]].to(x.device, x.dtype).sqrt().reshape(1, -1, 1)
                    engines[name].add_batch(x, o.data)
                return f
            handles = [subset[n].register_forward_hook(add_batch(n)) for n in subset]
            for j in range(NSAMPLES):
                cur["j"] = j
                blk(inps[j].unsqueeze(0), attention_mask=mask)
            for h in handles:
                h.remove()
            Hs.append({n: e.H.clone() for n, e in engines.items()})
        out["H_rel_diff"] = {n: rel(Hs[0][n], Hs[1][n]) for n in subset}
        out["H_sum"] = {n: float(Hs[0][n].double().sum()) for n in subset}
        print("H_w rel diff", out["H_rel_diff"], flush=True)

        out["tube"] = {}
        # Variantes: tubo completo, solo S (r = 0), solo L (rho = 0) y Q sola (r = 0, rho = 0: solo ADMM-H)
        variants = {"full": {}, "s_only": {"rank": 0}, "l_only": {"sparsity": 0.0},
                    "q_only": {"rank": 0, "sparsity": 0.0}}
        for name, eng in engines.items():
            out["tube"][name] = {}
            for vname, extra in variants.items():
                runs = []
                for rep in range(args.reps):
                    set_seed(SEED)
                    r = tube_compress(eng, **dict(cfg, **extra))
                    runs.append({"err": r["functional_error"], "target": r["internals"]["target"].clone(),
                                 "W": r["W_approx"].clone()})
                rec = {"err": [x["err"] for x in runs],
                       "target_rel_diff": [rel(runs[0]["target"], x["target"]) for x in runs[1:]],
                       "W_rel_diff": [rel(runs[0]["W"], x["W"]) for x in runs[1:]],
                       "target_sum": float(runs[0]["target"].double().sum()),
                       "W_sum": float(runs[0]["W"].double().sum())}
                out["tube"][name][vname] = rec
                print("RES", name, vname, rec, flush=True)
    (RESULTS / f"nondet_check{args.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
