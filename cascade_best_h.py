#!/usr/bin/env python3
"""
El método con la vara H en lugar de H_w, en el modelo (2026-12-01). Con la cascada de viab_best.py.

Brazo best_h: el método (tubo r = 16 elige L y S, Q con joint_q_free_scale sobre W - L - S con S fija) con
token_weights = None, así que la H que acumula cada matriz es H = sum_t x_t x_t^T y cambian los pivotes del tubo, la S
elegida, la métrica del ADMM y el reajuste final. Mismo mapa K-FAC a 3.0, semilla 42, una realización.
Se compara con la cascada del método con H_w (viab_best: KL val 0.1868, PPL val 33.55, test 32.26).

Uso (desde la raíz del repositorio):  python cascade_best_h.py   ->  results/cascade_best_h_b3.0_s42.json
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch

import joint_admm
from viab_best import best_wrapper, ARM_CFGS
from pipeline import DEV, evaluate_ppl, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from cascade_fisher import kl_val, N_EVAL
from provenance import GIT

LAB = Path(__file__).resolve().parent
OUT = LAB / "results" / "cascade_best_h_b3.0_s42.json"
SEED, SEQ, BUDGET = 42, 2048, 3.0


def main():
    t0 = time.time()
    joint_admm.joint_admm = best_wrapper
    bit_map = next(x["bit_map"] for x in json.loads((LAB / "results" / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    set_seed(SEED)
    dataloader, testenc = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        orig = get_opt("facebook/opt-125m").to(DEV).eval()
        ref_lp = [torch.log_softmax(orig(b).logits.float(), -1).half().cpu() for b in batches]
        del orig
    torch.cuda.empty_cache()
    set_seed(SEED)
    model = get_opt("facebook/opt-125m")
    out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=None,
                               cross_seed=SEED + 21, **ARM_CFGS["best"])
    model = model.to(DEV).eval()
    with torch.no_grad():
        r = {"git": GIT, "bits": out["avg_effective_bits"], "kl_val": kl_val(model, ref_lp, batches),
             "ppl_val": evaluate_ppl(model, valenc, DEV), "ppl_test": evaluate_ppl(model, testenc, DEV),
             "seconds": time.time() - t0}
    print("best_h", r, flush=True)
    OUT.write_text(json.dumps({"git": GIT, "bit_map": bit_map, "arms": {"best_h": r},
                               "ref_hw": {"source": "eval_viab_best_b3.0_s42.json", "kl_val": 0.18677,
                                          "ppl_val": 33.554, "ppl_test": 32.263}}, indent=1))


if __name__ == "__main__":
    main()
