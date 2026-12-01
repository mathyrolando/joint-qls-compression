#!/usr/bin/env python3
"""
Cascada: ADMM-Q con escala libre (free_scale_quant.py) contra ADMM-H dentro del método actual (2026-11-21).
Con la estructura de joint_cascade.py.

Brazos, OPT-125M, 3.0 bits (mapa K-FAC de rd_alloc.json), semilla 42, tubo con r = 16 y ρ = 0.25%, bloque en orden,
H_w por token, mismos bits (solo cambia cómo se cuantiza Q; L y S salen del tubo igual):
  ref         tubo + ADMM-H (la referencia de fisher_alloc.py y joint_cascade.py)
  free_scale  tubo + ADMM-H + ADMM-Q con escala libre sobre el mismo W - L - S, arrancando de ADMM-H
El brazo free_scale usa el gancho joint= de tube_compress: se reemplaza joint_admm.joint_admm por un envoltorio que
corre free_scale_quant y devuelve Q + L + S (sin tocar tube.py ni pipeline.py).
Realización afuera, brazos adentro (k = 0 sin perturbar, k >= 1 perturba W en 1e-5).

Uso (desde la raíz del repositorio):  python cascade_free_scale.py [--k 3]
"""
from __future__ import annotations
import argparse
import json
import statistics
from pathlib import Path

import torch

import joint_admm
from free_scale_quant import free_scale_quant
from pipeline import DEV, evaluate_ppl, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import TUBE, get_wikitext2_val
from cascade_fisher import kl_val
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
CKPT = Path(__file__).resolve().parent / "checkpoints"
SEED, BUDGET, N_EVAL = 42, 3.0, 16
BASE = dict(TUBE, quantizer="admm_h", grid="search", true_sequential=True)
ARM_CFGS = {"ref": dict(BASE), "free_scale": dict(BASE, joint="hw")}
STATS = []


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    out = free_scale_quant(eng, W, L0 + S0, Q0, scale0, zero0, wbits, groupsize)
    STATS.append({"f_init": out["f_init"], "f_best": out["f_best"], "best_stage": out["best_stage"], "wbits": wbits})
    Q = out["Q"]
    return {"W_approx": Q + L0 + S0, "Q": Q, "L": L0, "S": S0, "Q_idx": None, "Q_zero": None, "Q_scale": None,
            "joint_f_init": out["f_init"], "joint_f": out["f_best"], "joint_phase_f": out["f_best"],
            "joint_best_stage": out["best_stage"], "joint_best_it": out["best_it"], "joint_refreshed": None,
            "joint_cond": None, "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--arms", nargs="+", default=list(ARM_CFGS), choices=list(ARM_CFGS))
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    joint_admm.joint_admm = wrapper  # tube_compress lo importa al llamarlo
    out_path = RESULTS / f"cascade_free_scale_b{BUDGET}_s{SEED}.json"
    CKPT.mkdir(exist_ok=True)
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    set_seed(SEED)
    dataloader, testenc = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
    result = json.loads(out_path.read_text()) if out_path.exists() else {}
    result.update({"model": "facebook/opt-125m", "budget": BUDGET, "seed": SEED, "eps": args.eps,
                   "arm_cfgs": ARM_CFGS, "bit_map": bit_map})
    seqlen = 2048
    batches = [valenc.input_ids[:, i * seqlen:(i + 1) * seqlen].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        ref = get_opt("facebook/opt-125m").to(DEV).eval()
        ref_lp = [torch.log_softmax(ref(b).logits.float(), -1).half().cpu() for b in batches]
        del ref
        torch.cuda.empty_cache()
    arms = result.get("arms", {})
    for k, arm in [(k, a) for k in range(args.k) for a in args.arms]:
        name = arm if k == 0 else f"{arm}#k{k}"
        if name in arms and not args.redo:
            print("ya está, se saltea:", name, flush=True)
            continue
        STATS.clear()
        set_seed(SEED)
        model = get_opt("facebook/opt-125m")
        cfg = dict(ARM_CFGS[arm], cross_seed=SEED + 21)
        kw = {"perturb": (args.eps, k)} if k > 0 else {}
        out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw,
                                   checkpoint=str(CKPT / f"cascade_free_scale_{name.replace('#', '_')}.pt"),
                                   **kw, **cfg)
        model = model.to(DEV).eval()
        summ = {}
        if STATS:
            r = [s["f_best"] / s["f_init"] for s in STATS]
            summ = {"n": len(r), "ratio_median": statistics.median(r), "better": sum(x < 1 for x in r),
                    "ratio_median_by_bits": {b: statistics.median(s["f_best"] / s["f_init"] for s in STATS
                                                              if s["wbits"] == b) for b in {s["wbits"] for s in STATS}}}
        with torch.no_grad():
            arms[name] = {"git": GIT, "bits": out["avg_effective_bits"], "kl_val": kl_val(model, ref_lp, batches),
                          "ppl_val": evaluate_ppl(model, valenc, DEV), "ppl_test": evaluate_ppl(model, testenc, DEV),
                          "per_matrix_summary": summ}
        print(name, arms[name], flush=True)
        result["arms"] = arms
        out_path.write_text(json.dumps(result, indent=2))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
