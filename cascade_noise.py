#!/usr/bin/env python3
"""
Ruido del resultado en cascada ante una perturbación mínima de W, por método, y efecto de la calibración en orden.

Antecedentes: la misma referencia (tubo con H_w en orden, 3.0, semilla 42) dio PPL val con desvío 0.25 y KL con 2.3%
en corridas idénticas sin modo determinista (nondet_check.py). Por matriz y sin cascada, una perturbación de 1e-5
cambia ~20% la matriz final de Q sola y del tubo, pero el daño (Fisher exacta) solo 1.2-1.4%, y la suma sobre
matrices 0.4% (l_lottery.py): la variación de la cascada no sale de cada matriz por separado.

Acá, con modo determinista, cada brazo se comprime en cascada K veces: k = 0 sin perturbar y k >= 1 con
W (1 + eps z_k) en cada matriz (eps = 1e-5, run_compression_mode(perturb=)). Brazos (cascade_fisher.ARM_CFGS):
tube_tokw_seq, tube_tokw (sin orden dentro del bloque), q_g128_tokw_seq y q_g128_tokw. Mide KL val, PPL val y test.

Predicción escrita antes de correr:
  1. tubo: desvío de PPL val entre 0.15 y 0.35 y de KL entre 1.5% y 3% (lo mismo que daba la GPU sin modo
     determinista: la perturbación reproduce ese ruido).
  2. Q sola: desvío dentro de un factor 2 del tubo (su cuantizador es igual de sensible por matriz).
  3. en orden contra sin orden: diferencia de medias menor que un desvío en el tubo y en Q sola (sin efecto).

Uso (desde la raíz del repositorio):  python cascade_noise.py [--k 4] [--arms ...] [--budget 3.0] [--seed 42] [--tag x]
"""
from __future__ import annotations
import argparse
import json
import statistics as st
from pathlib import Path

import torch

from pipeline import DEV, evaluate_ppl, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from cascade_fisher import ARM_CFGS, kl_val, N_EVAL
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
CKPT = Path(__file__).resolve().parent / "checkpoints"  # puntos de control por bloque (fuera de git)
DEFAULT_ARMS = ["tube_tokw_seq", "q_g128_tokw_seq", "tube_tokw", "q_g128_tokw"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS, choices=list(ARM_CFGS))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--budget", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out_path = RESULTS / f"cascade_noise{args.tag}.json"
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == args.budget)
    set_seed(args.seed)
    dataloader, testenc = get_wikitext2(nsamples=128, seed=args.seed, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    seqlen = 2048
    batches = [valenc.input_ids[:, i * seqlen:(i + 1) * seqlen].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        ref = get_opt("facebook/opt-125m").to(DEV).eval()
        ref_lp = [torch.log_softmax(ref(b).logits.float(), -1).half().cpu() for b in batches]
        del ref
        torch.cuda.empty_cache()
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=args.seed)

    res = {"git": GIT, "budget": args.budget, "seed": args.seed, "eps": args.eps, "k": args.k, "arms": {}}
    # Se puede frenar y relanzar con los mismos argumentos: las realizaciones que ya están en el JSON se saltean y
    # la que quedó a medias sigue desde su último bloque (punto de control en checkpoints/)
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        if all(prev.get(q) == res[q] for q in ("budget", "seed", "eps")):
            res["arms"], res["git_prev"] = prev["arms"], prev.get("git")
    # Realización por fuera y brazos por dentro: si se corta, quedan todos los brazos con las mismas realizaciones
    for k in range(args.k):
        for arm in args.arms:
            if any(x["k"] == k for x in res["arms"].get(arm, [])):
                print("ya está, se saltea:", arm, k, flush=True)
                continue
            cfg = dict(ARM_CFGS[arm], bit_map=bit_map)
            if cfg.pop("tokw", False):
                cfg["token_weights"] = tokw
            if k > 0:
                cfg["perturb"] = (args.eps, k)
            set_seed(args.seed)
            model = get_opt("facebook/opt-125m")
            out = run_compression_mode(model, dataloader, DEV, nsamples=128,
                                       checkpoint=str(CKPT / f"cascade_noise{args.tag}_{arm}_k{k}.pt"), **cfg)
            model = model.to(DEV).eval()
            with torch.no_grad():
                r = {"k": k, "git": GIT, "bits": out["avg_effective_bits"], "kl_val": kl_val(model, ref_lp, batches),
                     "ppl_val": evaluate_ppl(model, valenc, DEV), "ppl_test": evaluate_ppl(model, testenc, DEV)}
            res["arms"].setdefault(arm, []).append(r)
            print("RES", arm, r, flush=True)
            del model
            torch.cuda.empty_cache()
            out_path.write_text(json.dumps(res, indent=1))
    res["summary"] = {arm: {q: {"mean": st.mean(x[q] for x in rs), "sd": st.stdev(x[q] for x in rs) if len(rs) > 1 else 0.0}
                            for q in ("kl_val", "ppl_val", "ppl_test")} for arm, rs in res["arms"].items()}
    print("SUMMARY", json.dumps(res["summary"], indent=1), flush=True)
    out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
