#!/usr/bin/env python3
"""
Tablas por matriz del método nuevo (2026-11-30). Misma mecánica que compare_l.py: 72 matrices,
entradas del modelo ORIGINAL (el envoltorio devuelve W sin cambios), b uniforme por pasada, vara H_w (Metric de
joint_admm, amortiguada y normalizada).

El pipeline corre el tubo con r = 16 (config de la referencia de joint_cascade) y el gancho joint= recibe su
resultado: Q0 (ADMM-H sobre W - L - S), L0 y S0. Brazos:
  tube        tubo r = 16 + ADMM-H                                       [b + 0.125 + bits de L + bits de S]
  best        el método: L0 y S0 fijas, joint_q_free_scale sobre W - L0   [igual que tube]
  q128, q96   Q pura con el cuantizador del método (joint_q_free_scale con S = 0), g = 128 y 96   [b + 32/g]
  q128_admmh  Q pura con ADMM-H, g = 128                                   [b + 0.25]
El método gasta b + 0.29 en las cuadradas y b + 0.245 en fc1 y fc2: q128 gasta menos en las cuadradas y casi lo
mismo en fc1 y fc2; q96 (b + 0.333) gasta más en todas.
Control: f del arranque del método (ADMM-H sobre W - L - S dentro de joint_q_free_scale) igual a f de tube.

Uso (desde la raíz del repositorio):  python compare_best.py [--seed 42] [--bits 2 3 4]
Escribe results/compare_best_s<seed>.json después de cada b (retoma los b ya hechos).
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
from joint_qs_free import admm_h_on
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
ARMS = ["tube", "best", "q128", "q96", "q128_admmh"]
RANK, L_BITS = 16, 3
RECORDS = []


def s_bits(S):
    m, n = S.shape
    return sparse_bits(m, n, S, "unstructured", 4, "rowcount", 0)["total"] / (m * n)


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == RANK and groupsize == 256
    t0 = time.time()
    m, n = W.shape
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)

    def f(Wh):
        return met.f((Wh - W) * met.d)

    extra = 32 / 256 + lowrank_bits(m, n, RANK, L_BITS, "col") / (m * n) + s_bits(S0)
    rec = {"wbits": wbits, "k": k, "bits": {"tube": wbits + extra, "best": wbits + extra,
                                            "q128": wbits + 32 / 128, "q96": wbits + 32 / 96,
                                            "q128_admmh": wbits + 32 / 128}}
    rec["f_tube"] = f(Q0 + L0 + S0)
    o = joint_q_free_scale(eng, W - L0, k, wbits, 256, S_init=S0)
    rec.update(f_best=o["f_best"], f_best_start=o["f_naive"], best_stage=o["best_stage"])
    Z = torch.zeros_like(W)
    for g in (128, 96):
        o = joint_q_free_scale(eng, W, k, wbits, g, S_init=Z)
        rec[f"f_q{g}"] = o["f_best"]
    Qa, _, _ = admm_h_on(eng, W, wbits, 128, 0.70)
    rec["f_q128_admmh"] = f(Qa)
    rec["seconds"] = time.time() - t0
    RECORDS.append(rec)
    print("mat", (m, n), {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "bits"},
          flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    # W sin cambios: el bloque siguiente ve las entradas del modelo original.
    return {"W_approx": W.clone(), "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": rec["f_tube"], "joint_f": rec["f_tube"], "joint_phase_f": rec["f_tube"],
            "joint_best_stage": "init", "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None,
            "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs, names):
    out = {"n": len(recs), "bits_mean": {a: statistics.mean(r["bits"][a] for r in recs) for a in ARMS}}
    pairs = [("tube", "best"), ("q128", "best"), ("q96", "best"), ("q128", "tube"), ("q128", "q128_admmh"),
             ("tube", "best_start")]
    for a, b in pairs:
        v = [r[f"f_{b}"] / r[f"f_{a}"] for r in recs]
        out[f"{b}_vs_{a}"] = {"median": statistics.median(v), "below_1": sum(x < 1 for x in v),
                              "min": min(v), "max": max(v)}
    out["by_type"] = {t: {f"{b}_vs_{a}": statistics.median(recs[i][f"f_{b}"] / recs[i][f"f_{a}"]
                                                             for i, nm in enumerate(names) if nm == t)
                          for a, b in pairs[:4]} for t in sorted(set(names))}
    out["best_stage"] = {s: sum(r["best_stage"] == s for r in recs) for s in {r["best_stage"] for r in recs}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--blocks", type=int, default=12)
    args = ap.parse_args()
    out_path = RESULTS / f"compare_best_s{args.seed}.json"
    joint_admm.joint_admm = wrapper  # tube_compress lo importa al llamarlo
    result = json.loads(out_path.read_text()) if out_path.exists() else {"git": GIT, "seed": args.seed,
                                                                         "arms": ARMS, "by_bits": {}}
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
        model.model.decoder.layers = model.model.decoder.layers[:args.blocks]
        bit_map = {f"{i}.{n}": b for i in range(args.blocks)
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
        result["by_bits"][str(b)] = {
            "git": GIT, "seconds": time.time() - t0, "summary": summ,
            "per_matrix": [{"layer_idx": s["layer_idx"], "layer_name": s["layer_name"], **rec}
                           for s, rec in zip(stats, RECORDS)]}
        out_path.write_text(json.dumps(result, indent=2))
        print("escrito", out_path, b, f"{time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
