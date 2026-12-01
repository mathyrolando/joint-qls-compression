#!/usr/bin/env python3
"""
Control de v3 con S fija (2026-11-21): ¿la ganancia de v3 viene de mover Q y S juntas o de cuantizar mejor Q?
Copia de compare_refit.py con un brazo más: v3_frozen = joint_q_free_scale (v3 sin paso de S).

Mismas 12 matrices, bits y vara H_w que compare_qs_v3.py. Brazos por matriz:
  actual          tubo r = 0 + ADMM-H
  actual_refit    lo mismo y después (s, z) por mínimos cuadrados en la vara con los K de ADMM-H fijos
                  (joint_qs_v3.refit_scales_f, la misma función del candidato de v3); se usa si baja f
  naive           S = k mayores de |W_ij| d_j + ADMM-H
  naive_refit     lo mismo con el reajuste
  v3              joint_qs_v3 (desde naive)
Si v3 / naive_refit queda cerca de 1, la ganancia de v3 es el reajuste y no la unificación.

Uso (desde la raíz del repositorio):  python compare_frozen.py [--blocks 2]
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import joint_admm
from joint_admm import Metric
from joint_qs_free import admm_h_on, naive_S
from joint_qs_v3 import joint_qs_v3, refit_scales_f
from joint_q_free_scale import joint_q_free_scale
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
SEED, BUDGET = 42, 3.0
RECORDS = []


def refit(met, Q, s, z, S, W, wbits, groupsize):
    maxq = 2 ** wbits - 1
    K = torch.round(Q / s + z).clamp(0, maxq)
    f0 = met.f((Q + S - W) * met.d)
    out = refit_scales_f(met, met.d, K, W - S, groupsize)
    if out is None:
        return f0, False
    f1 = met.f((out[2] + S - W) * met.d)
    return (f1, True) if f1 < f0 else (f0, False)


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == 0 and float(L0.abs().max()) == 0.0, "el arranque debe ser sin L"
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)
    f_actual = met.f((Q0 + S0 - W) * met.d)
    f_actual_refit, used_a = refit(met, Q0, scale0, zero0, S0, W, wbits, groupsize)
    Sn = naive_S(eng, W, met.d, k, 4)
    Qn, sn, zn = admm_h_on(eng, W - Sn, wbits, groupsize, 0.70)
    f_naive = met.f((Qn + Sn - W) * met.d)
    f_naive_refit, used_n = refit(met, Qn, sn, zn, Sn, W, wbits, groupsize)
    o3 = joint_qs_v3(eng, W, k, wbits, groupsize)
    of = joint_q_free_scale(eng, W, k, wbits, groupsize)
    rec = {"k": k, "wbits": wbits, "f_actual": f_actual, "f_actual_refit": f_actual_refit, "refit_used_actual": used_a,
           "f_naive": f_naive, "f_naive_refit": f_naive_refit, "refit_used_naive": used_n,
           "f_v3": o3["f_best"], "f_v3_naive": o3["f_naive"], "best_stage_v3": o3["best_stage"],
           "f_v3_frozen": of["f_best"], "best_stage_v3_frozen": of["best_stage"],
           "support_overlap_naive_v3": float(((Sn != 0) & (o3["S"] != 0)).sum()) / max(k, 1)}
    RECORDS.append(rec)
    print("refit", tuple(W.shape), {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in rec.items()}, flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    return {"W_approx": Q0 + L0 + S0, "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": f_actual, "joint_f": f_actual, "joint_phase_f": f_actual, "joint_best_stage": "init",
            "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None, "joint_pairswap": None,
            "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs):
    out = {"n": len(recs)}
    pairs = {"actual_refit_vs_actual": ("f_actual_refit", "f_actual"), "naive_vs_actual": ("f_naive", "f_actual"),
             "naive_refit_vs_actual": ("f_naive_refit", "f_actual"), "v3_vs_actual": ("f_v3", "f_actual"),
             "v3_vs_naive_refit": ("f_v3", "f_naive_refit"), "v3_vs_actual_refit": ("f_v3", "f_actual_refit"),
             "naive_refit_vs_actual_refit": ("f_naive_refit", "f_actual_refit"),
             "v3_frozen_vs_naive_refit": ("f_v3_frozen", "f_naive_refit"), "v3_vs_v3_frozen": ("f_v3", "f_v3_frozen"),
             "v3_frozen_vs_actual": ("f_v3_frozen", "f_actual")}
    for name, (a, b) in pairs.items():
        v = [r[a] / r[b] for r in recs]
        out[name] = {"median": statistics.median(v), "min": min(v), "max": max(v), "below_1": sum(x < 1 for x in v)}
    for name in ("refit_used_actual", "refit_used_naive"):
        out[name] = sum(r[name] for r in recs)
    for b in sorted({r["wbits"] for r in recs}):
        sub = [r for r in recs if r["wbits"] == b]
        out[f"b{b}"] = {name: statistics.median(r[a] / r[c] for r in sub) for name, (a, c) in pairs.items()}
        out[f"b{b}"]["n"] = len(sub)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=2)
    args = ap.parse_args()
    joint_admm.joint_admm = wrapper  # tube_compress lo importa al llamarlo
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
    set_seed(SEED)
    model = get_opt("facebook/opt-125m")
    model.model.decoder.layers = model.model.decoder.layers[:args.blocks]
    cfg = dict(ARM_CFGS["ref"], r=0, cross_seed=SEED + 21, joint="hw")
    t0 = time.time()
    out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw, **cfg)
    stats = out["layer_stats"]
    assert len(stats) == len(RECORDS)
    summ = summarize(RECORDS)
    print("summary", json.dumps(summ), flush=True)
    per_matrix = [{"layer_idx": s["layer_idx"], "layer_name": s["layer_name"], **rec} for s, rec in zip(stats, RECORDS)]
    path = RESULTS / f"compare_frozen_b{BUDGET}_s{SEED}.json"
    path.write_text(json.dumps({"git": GIT, "blocks": args.blocks, "budget": BUDGET, "seed": SEED,
                                "seconds": time.time() - t0, "summary": summ, "per_matrix": per_matrix}, indent=2))
    print("escrito", path, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
