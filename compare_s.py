#!/usr/bin/env python3
"""
¿Paga S con L presente? Por matriz, a 2, 3 y 4 bits (2026-12-01). Mecánica de compare_best.py:
72 matrices, entradas del modelo ORIGINAL (el envoltorio devuelve W sin cambios), b uniforme por pasada, vara H_w.

Brazos:
  full   el método: tubo r = 16, rho = 0.25% elige L0 y S0; joint_q_free_scale sobre W - L0 con S0 fija, g = 256
         [b + 0.125 + bits de L + bits de S]
  noS    el método sin S: tubo r = 16, rho = 0 elige L1; joint_q_free_scale sobre W - L1 con S = 0, g = 192
         [b + 0.167 + bits de L]: los bits de S (unos 0.04) van a grupos más chicos (32/192 - 32/256 = 0.042)
Control: el arranque de full (ADMM-H sobre W - L0 - S0) reproduce f del tubo.

Uso (desde la raíz del repositorio):  python compare_s.py [--seed 42] [--bits 2 3 4]
Escribe results/compare_s_s<seed>.json después de cada b (retoma los b ya hechos).
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import joint_admm
from engine import sparse_bits, lowrank_bits
from joint_admm import Metric
from joint_q_free_scale import joint_q_free_scale
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
RANK, L_BITS = 16, 3
RECORDS = []


def s_bits(S):
    m, n = S.shape
    return sparse_bits(m, n, S, "unstructured", 4, "rowcount", 0)["total"] / (m * n)


def tube_L_noS(eng, wbits):
    """L del tubo con r = 16 y sin componente rala (misma config que el método salvo sparsity = 0)."""
    from tube import tube_compress
    r = tube_compress(eng, wbits=wbits, rank=RANK, sparsity=0.0, groupsize=256, l_bits=L_BITS, s_val_bits=4,
                      s_index="rowcount", alpha_min=0.70, quantizer="admm_h", grid="search")
    assert float(r["S_q"].abs().max()) == 0.0
    return r["L_q"]


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == RANK and groupsize == 256
    t0 = time.time()
    m, n = W.shape
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)
    lb = lowrank_bits(m, n, RANK, L_BITS, "col") / (m * n)
    rec = {"wbits": wbits, "k": k, "bits_S": s_bits(S0),
           "bits": {"full": wbits + 32 / 256 + lb + s_bits(S0), "noS": wbits + 32 / 192 + lb}}
    rec["f_tube"] = met.f((Q0 + L0 + S0 - W) * met.d)
    o = joint_q_free_scale(eng, W - L0, k, wbits, 256, S_init=S0)
    rec.update(f_full=o["f_best"], f_full_start=o["f_naive"], stage_full=o["best_stage"])
    L1 = tube_L_noS(eng, wbits).to(W.dtype)
    o = joint_q_free_scale(eng, W - L1, k, wbits, 192, S_init=torch.zeros_like(W))
    rec.update(f_noS=o["f_best"], stage_noS=o["best_stage"])
    rec["seconds"] = time.time() - t0
    RECORDS.append(rec)
    print("mat", (m, n), {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "bits"},
          flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    return {"W_approx": W.clone(), "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": rec["f_tube"], "joint_f": rec["f_tube"], "joint_phase_f": rec["f_tube"],
            "joint_best_stage": "init", "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None,
            "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs, names):
    def ratios(a, b, idx=None):
        return [recs[i][f"f_{a}"] / recs[i][f"f_{b}"] for i in (idx if idx is not None else range(len(recs)))]
    out = {"n": len(recs), "bits_mean": {a: statistics.mean(r["bits"][a] for r in recs) for a in ("full", "noS")},
           "bits_S_median": statistics.median(r["bits_S"] for r in recs)}
    for a, b in (("full", "noS"), ("full_start", "tube"), ("full", "tube")):
        v = ratios(a, b)
        out[f"{a}_vs_{b}"] = {"median": statistics.median(v), "below_1": sum(x < 1 for x in v),
                              "min": min(v), "max": max(v)}
    out["by_type"] = {t: statistics.median(ratios("full", "noS", [i for i, nm in enumerate(names) if nm == t]))
                      for t in sorted(set(names))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    args = ap.parse_args()
    out_path = RESULTS / f"compare_s_s{args.seed}.json"
    joint_admm.joint_admm = wrapper
    result = json.loads(out_path.read_text()) if out_path.exists() else {"git": GIT, "seed": args.seed, "by_bits": {}}
    set_seed(args.seed)
    dataloader, _ = get_wikitext2(nsamples=128, seed=args.seed, model="facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=args.seed)
    for b in args.bits:
        if str(b) in result["by_bits"]:
            print("ya hecho", b, flush=True)
            continue
        RECORDS.clear()
        set_seed(args.seed)
        model = get_opt("facebook/opt-125m")
        bit_map = {f"{i}.{n}": b for i in range(12)
                   for n in ("self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.out_proj",
                             "fc1", "fc2")}
        cfg = dict(ARM_CFGS["ref"], cross_seed=args.seed + 21, joint="hw")
        assert cfg["r"] == RANK
        t0 = time.time()
        out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw, **cfg)
        stats = out["layer_stats"]
        assert len(stats) == len(RECORDS)
        names = [s["layer_name"].split(".")[-1] for s in stats]
        summ = summarize(RECORDS, names)
        print("summary", b, json.dumps(summ), flush=True)
        result["by_bits"][str(b)] = {"git": GIT, "seconds": time.time() - t0, "summary": summ,
                                     "per_matrix": [{"layer_idx": s["layer_idx"], "layer_name": s["layer_name"], **rec}
                                                    for s, rec in zip(stats, RECORDS)]}
        out_path.write_text(json.dumps(result, indent=2))
        print("escrito", out_path, b, f"{time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
