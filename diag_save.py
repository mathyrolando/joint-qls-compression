#!/usr/bin/env python3
"""
Diagnóstico de por qué la mejora por matriz de v3 no llega a la KL (2026-11-21). Paso 1: guardar pesos.

Corre las cascadas de cascade_v3.py en la realización 0 (sin perturbar, mismas configuraciones) y guarda los pesos
finales de las 72 matrices:
  actual  cascada propia del método actual sin L (tubo r = 0 + ADMM-H)
  v3      cascada propia de v3 (joint_qs_v3)
  hybrid  en la cascada del actual, v3 calculado sobre las mismas entradas que el actual en cada matriz (lo que midió
          fisher_v3); al modelo se le devuelve el actual
Pesos en fp16 (como quedan en el modelo) en checkpoints/diag_weights.pt (no va a git). Control: la KL val del actual y
de v3 tiene que dar la de cascade_v3 (0.2473 y 0.2430); se mide en diag_swap.py.

Uso (desde la raíz del repositorio):  python diag_save.py
"""
from __future__ import annotations
import time
from pathlib import Path
import json

import torch

import joint_admm
import cascade_v3
from joint_qs_v3 import joint_qs_v3
from pipeline import DEV, find_sublayers, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from provenance import GIT

LAB = Path(__file__).resolve().parent
OUT = LAB / "checkpoints" / "diag_weights.pt"
SEED, BUDGET = 42, 3.0
HYBRID = []


def hybrid_wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == 0
    o3 = joint_qs_v3(eng, W, k, wbits, groupsize)
    HYBRID.append({"W": (o3["Q"] + o3["S"]).half().cpu(), "wbits": wbits,
                   "f_actual": o3["metric"].f((Q0 + S0 - W) * o3["metric"].d), "f_v3": o3["f_best"]})
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    return {"W_approx": Q0 + L0 + S0, "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": 0.0, "joint_f": 0.0, "joint_phase_f": 0.0, "joint_best_stage": "init",
            "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None, "joint_pairswap": None,
            "joint_support_kept": 1.0, "joint_history": []}


def weights_of(model):
    out = {}
    for i, layer in enumerate(model.model.decoder.layers):
        for name, lin in find_sublayers(layer).items():
            out[(i, name)] = lin.weight.data.half().cpu().clone()
    return out


def main():
    bit_map = next(x["bit_map"] for x in json.loads((LAB / "results" / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
    saved = torch.load(OUT, weights_only=False) if OUT.exists() else {"git": GIT}
    for arm in ("actual", "v3"):
        if arm in saved:
            print("ya está:", arm, flush=True)
            continue
        t0 = time.time()
        HYBRID.clear()
        if arm == "actual":
            # El brazo actual con el gancho joint= que devuelve el actual sin cambios y guarda v3 sobre sus entradas
            joint_admm.joint_admm = hybrid_wrapper
            cfg = dict(cascade_v3.ARM_CFGS["actual"], joint="hw")
        else:
            joint_admm.joint_admm = cascade_v3.wrapper
            cfg = dict(cascade_v3.ARM_CFGS["v3"])
        set_seed(SEED)
        model = get_opt("facebook/opt-125m")
        out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw,
                                   cross_seed=SEED + 21, **cfg)
        saved[arm] = weights_of(model)
        saved[arm + "_bits"] = out["avg_effective_bits"]
        if arm == "actual":
            stats = out["layer_stats"]
            assert len(stats) == len(HYBRID)
            saved["hybrid"] = {(s["layer_idx"], s["layer_name"]): h["W"] for s, h in zip(stats, HYBRID)}
            saved["hybrid_meta"] = {(s["layer_idx"], s["layer_name"]): {kk: v for kk, v in h.items() if kk != "W"}
                                    for s, h in zip(stats, HYBRID)}
            saved["wbits"] = {(s["layer_idx"], s["layer_name"]): h["wbits"] for s, h in zip(stats, HYBRID)}
        saved["git_" + arm] = GIT
        torch.save(saved, OUT)
        print("guardado", arm, f"{time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()
    print("fin", OUT)


if __name__ == "__main__":
    main()
