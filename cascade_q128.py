#!/usr/bin/env python3
"""
Cascada de Q pura con el cuantizador del método y g = 128, a bits casi iguales que el método nuevo (2026-11-30).
Copia de cascade_q192.py con g = 128 y solo el brazo q128 (la referencia y el método están en viab_best.py, misma
configuración, mapa y semilla).

Mismo protocolo: OPT-125M, mapa K-FAC a 3.0 de rd_alloc.json, semilla 42, bloque en orden, H_w por token, KL val en
16 ventanas. q128: Q pura (S = 0, L = 0) con q_free.q_free_scale, g = 128, que con el mapa K-FAC gasta
2.5 + 32/128 = 2.75 bits, contra 2.761 del método (tubo r = 16 + ADMM de escala libre) y de tubo + ADMM-H, y los
mismos 2.75 de GPTQ, AWQ y SRR en rivals_cascade.

Uso (desde la raíz del repositorio):  python cascade_q128.py --k 1 --arms q128
"""
from __future__ import annotations
import argparse
import json
import statistics
from pathlib import Path

import torch

import joint_admm
from joint_admm import Metric
from q_free import q_free_scale
from pipeline import DEV, evaluate_ppl, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import TUBE, get_wikitext2_val
from cascade_fisher import kl_val
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
CKPT = Path(__file__).resolve().parent / "checkpoints"
SEED, BUDGET, N_EVAL = 42, 3.0, 16
BASE = dict(TUBE, quantizer="admm_h", grid="search", true_sequential=True)
ARM_CFGS = {"q128": dict(BASE, r=0, sparsity=0.0, groupsize=128, joint="hw")}
STATS = []


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == 0 and float(L0.abs().max()) == 0.0 and groupsize == 128
    assert float(S0.abs().max()) == 0.0, "q128 es sin S"
    out = q_free_scale(eng, W, wbits, groupsize)
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)
    f_tube = met.f((Q0 - W) * met.d)
    STATS.append({"f_init": f_tube, "f_best": out["f_best"], "best_stage": out["best_stage"], "wbits": wbits})
    Q = out["Q"]
    return {"W_approx": Q, "Q": Q, "L": L0, "S": S0, "Q_idx": None, "Q_zero": None, "Q_scale": None,
            "joint_f_init": f_tube, "joint_f": out["f_best"], "joint_phase_f": out["f_best"],
            "joint_best_stage": out["best_stage"], "joint_best_it": -1, "joint_refreshed": None,
            "joint_cond": None, "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--arms", nargs="+", default=list(ARM_CFGS), choices=list(ARM_CFGS))
    args = ap.parse_args()
    joint_admm.joint_admm = wrapper
    out_path = RESULTS / f"cascade_q128_b{BUDGET}_s{SEED}.json"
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
        if name in arms:
            print("ya está, se saltea:", name, flush=True)
            continue
        STATS.clear()
        set_seed(SEED)
        model = get_opt("facebook/opt-125m")
        cfg = dict(ARM_CFGS[arm], cross_seed=SEED + 21)
        kw = {"perturb": (args.eps, k)} if k > 0 else {}
        out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw,
                                   checkpoint=str(CKPT / f"cascade_q128_{name.replace('#', '_')}.pt"),
                                   **kw, **cfg)
        model = model.to(DEV).eval()
        summ = {}
        if STATS:
            r = [s["f_best"] / s["f_init"] for s in STATS]
            summ = {"n": len(r), "ratio_vs_tube_q_median": statistics.median(r), "better": sum(x < 1 for x in r),
                    "best_stage": {st: sum(s["best_stage"] == st for s in STATS) for st in {s["best_stage"] for s in STATS}}}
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
