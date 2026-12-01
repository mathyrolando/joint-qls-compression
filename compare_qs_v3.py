#!/usr/bin/env python3
"""
Comparación de métodos para Q + S sin L con la versión 3 del ADMM (2026-11-20).
Copia de compare_qs.py con un brazo más: v3 = joint_qs_v3 (escala dentro de la proyección de Q).

Brazos con los mismos bits (b por matriz del mapa K-FAC a 3.0, g = 256, k = 0.25%, S a 4 bits):
  actual     tubo con r = 0 (S por excedente) + ADMM-H sobre W - S
  ingenuo    S = los k de mayor |W_ij| d_j + ADMM-H sobre W - S
  unificado  ADMM conjunto de Q + S desde el ingenuo, con la grilla que sigue a S (joint_qs_free.py)
Vara H_w (la del motor), primeros bloques de OPT-125M, bloque en orden. El brazo actual sale del pipeline (gancho
joint= de tube_compress, reemplazando joint_admm.joint_admm por un envoltorio que devuelve el arranque sin cambios),
así que todas las matrices ven las entradas de la referencia sin L. Se mide f = tr(E H E^T) de lo que se guardaría
y los bits de S (el índice por conteo de fila depende del soporte).

Uso (desde la raíz del repositorio):  python compare_qs_v3.py [--blocks 2]
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import joint_admm
from engine import sparse_bits
from joint_qs_free import joint_qs_free
from joint_qs_v3 import joint_qs_v3
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
SEED, BUDGET = 42, 3.0
RECORDS = []


def s_bits(S):
    m, n = S.shape
    return sparse_bits(m, n, S, "unstructured", 4, "rowcount", 0)["total"] / (m * n)


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == 0 and float(L0.abs().max()) == 0.0, "el arranque debe ser sin L"
    t0 = time.time()
    out = joint_qs_free(eng, W, k, wbits, groupsize)
    t1 = time.time()
    o3 = joint_qs_v3(eng, W, k, wbits, groupsize)
    met = out["metric"]
    f_actual = met.f((Q0 + S0 - W) * met.d)
    rec = {"k": k, "wbits": wbits, "cond": out["cond"], "seconds_v2": t1 - t0, "seconds_v3": time.time() - t1,
           "f_actual": f_actual, "f_naive": out["f_naive"], "f_naive_v3": o3["f_naive"],
           "f_unified": out["f_best"], "f_phase": out["f_phase"], "best_stage": out["best_stage"],
           "f_v3": o3["f_best"], "f_phase_v3": o3["f_phase"], "best_stage_v3": o3["best_stage"],
           "n_refit_used_v3": o3["n_refit_used"],
           "bits_S": {"actual": s_bits(S0), "naive": s_bits(out["S_naive"]), "unified": s_bits(out["S"]),
                      "v3": s_bits(o3["S"])},
           "support_overlap_actual_unified": float(((S0 != 0) & (out["S"] != 0)).sum()) / max(k, 1),
           "support_overlap_actual_naive": float(((S0 != 0) & (out["S_naive"] != 0)).sum()) / max(k, 1),
           "support_overlap_naive_v3": float(((o3["S_naive"] != 0) & (o3["S"] != 0)).sum()) / max(k, 1),
           "history": out["history"], "history_v3": o3["history"]}
    RECORDS.append(rec)
    print("compare", eng.W_orig.shape, {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in rec.items()
                                        if kk not in ("history", "history_v3", "bits_S")}, flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    return {"W_approx": Q0 + L0 + S0, "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": f_actual, "joint_f": f_actual, "joint_phase_f": f_actual, "joint_best_stage": "init",
            "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None, "joint_pairswap": None,
            "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs):
    ratio = lambda a, b: [r[a] / r[b] for r in recs]  # noqa: E731
    out = {"n": len(recs)}
    for name, (a, b) in {"naive_vs_actual": ("f_naive", "f_actual"), "unified_vs_actual": ("f_unified", "f_actual"),
                         "unified_vs_naive": ("f_unified", "f_naive"), "phase_vs_actual": ("f_phase", "f_actual"),
                         "v3_vs_actual": ("f_v3", "f_actual"), "v3_vs_naive": ("f_v3", "f_naive_v3"),
                         "phase_v3_vs_naive": ("f_phase_v3", "f_naive_v3"),
                         "phase_v3_vs_actual": ("f_phase_v3", "f_actual")}.items():
        v = ratio(a, b)
        out[name] = {"median": statistics.median(v), "min": min(v), "max": max(v), "below_1": sum(x < 1 for x in v),
                     "below_0.98": sum(x < 0.98 for x in v)}
    out["best_stage"] = {st: sum(r["best_stage"] == st for r in recs) for st in {r["best_stage"] for r in recs}}
    out["best_stage_v3"] = {st: sum(r["best_stage_v3"] == st for r in recs) for st in {r["best_stage_v3"] for r in recs}}
    out["bits_S_median"] = {a: statistics.median(r["bits_S"][a] for r in recs) for a in ("actual", "naive", "unified", "v3")}
    out["overlap_actual_unified_median"] = statistics.median(r["support_overlap_actual_unified"] for r in recs)
    out["overlap_actual_naive_median"] = statistics.median(r["support_overlap_actual_naive"] for r in recs)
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
    path = RESULTS / f"compare_qs_v3_b{BUDGET}_s{SEED}.json"
    path.write_text(json.dumps({"git": GIT, "blocks": args.blocks, "budget": BUDGET, "seed": SEED,
                                "seconds": time.time() - t0, "summary": summ, "per_matrix": per_matrix}, indent=2))
    print("escrito", path, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
