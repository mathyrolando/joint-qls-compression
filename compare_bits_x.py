#!/usr/bin/env python3
"""
Métrica propia por matriz contra bits, brazos extra y otra semilla (2026-11-28). Misma mecánica que
compare_bits.py (72 matrices, entradas del modelo ORIGINAL porque el envoltorio devuelve W sin cambios, b uniforme por
pasada, vara H_w de la Metric de joint_admm), con brazos elegibles y semilla elegible.

Brazos (el tubo "actual" se mide siempre, sirve de control contra compare_bits_s42.json):
  actual  tubo r = 0 (S por excedente, k = 0.25%, S a 4 bits) + ADMM-H, g = 256     [b + 0.125 + bits de S]
  v3      joint_qs_v3, g = 256                                                     [b + 0.125 + bits de S]
  frozen  joint_q_free_scale (v3 sin paso de S: S por magnitud fija), g = 256        [b + 0.125 + bits de S]
  tubes   joint_q_free_scale con la S del tubo fija (la misma S0 del brazo actual)   [b + 0.125 + bits de S]
  noadmmh joint_qs_v3 sin ADMM-H al arrancar ni al cerrar (grilla inicial por búsqueda de alpha), g = 256
  q256    Q pura con el cuantizador de v3 (S = 0), g = 256                         [b + 0.125]
  q192    lo mismo con g = 192 (a igual bits que v3: b + 0.1667)                   [b + 0.1667]
  q128    lo mismo con g = 128                                                     [b + 0.25]

Uso (desde la raíz del repositorio):  python compare_bits_x.py --seed 42 --arms q192 frozen [--bits 2 3 4] [--tag ...]
Escribe results/compare_bits_x_s<seed><tag>.json después de cada b (retoma los b ya hechos).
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
from joint_admm import Metric
from joint_qs_v3 import joint_qs_v3
from joint_q_free_scale import joint_q_free_scale
from q_free import q_free_scale
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
ALL_ARMS = ("v3", "frozen", "tubes", "noadmmh", "q256", "q192", "q128")
RECORDS = []
ARMS = []


def s_bits(S):
    m, n = S.shape
    return sparse_bits(m, n, S, "unstructured", 4, "rowcount", 0)["total"] / (m * n)


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == 0 and float(L0.abs().max()) == 0.0 and groupsize == 256
    t0 = time.time()
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)
    rec = {"wbits": wbits, "k": k, "f_actual": met.f((Q0 + S0 - W) * met.d),
           "bits": {"actual": wbits + 32 / 256 + s_bits(S0)}}
    if "v3" in ARMS:
        o = joint_qs_v3(eng, W, k, wbits, 256)
        rec.update(f_v3=o["f_best"], best_stage_v3=o["best_stage"])
        rec["bits"]["v3"] = wbits + 32 / 256 + s_bits(o["S"])
    if "noadmmh" in ARMS:
        o = joint_qs_v3(eng, W, k, wbits, 256, use_admmh=False)
        rec.update(f_noadmmh=o["f_best"], best_stage_noadmmh=o["best_stage"])
        rec["bits"]["noadmmh"] = wbits + 32 / 256 + s_bits(o["S"])
    if "frozen" in ARMS:
        o = joint_q_free_scale(eng, W, k, wbits, 256)
        rec.update(f_frozen=o["f_best"], best_stage_frozen=o["best_stage"])
        rec["bits"]["frozen"] = wbits + 32 / 256 + s_bits(o["S"])
    if "tubes" in ARMS:
        o = joint_q_free_scale(eng, W, k, wbits, 256, S_init=S0)
        rec.update(f_tubes=o["f_best"], best_stage_tubes=o["best_stage"])
        rec["bits"]["tubes"] = wbits + 32 / 256 + s_bits(S0)
    for g in (256, 192, 128):
        if f"q{g}" in ARMS:
            o = q_free_scale(eng, W, wbits, g)
            rec.update({f"f_q{g}": o["f_best"], f"f_q{g}_admmh": o["f_admmh"], f"best_stage_q{g}": o["best_stage"]})
            rec["bits"][f"q{g}"] = wbits + 32 / g
    rec["seconds"] = time.time() - t0
    RECORDS.append(rec)
    print("mat", tuple(W.shape), {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in rec.items()},
          flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    # W sin cambios: el bloque siguiente ve las entradas del modelo original.
    return {"W_approx": W.clone(), "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": rec["f_actual"], "joint_f": rec["f_actual"], "joint_phase_f": rec["f_actual"],
            "joint_best_stage": "init", "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None,
            "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs):
    arms = ["actual"] + [a for a in ALL_ARMS if a in ARMS]
    out = {"n": len(recs), "bits_mean": {a: statistics.mean(r["bits"][a] for r in recs) for a in arms}}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            v = [r[f"f_{b}"] / r[f"f_{a}"] for r in recs]
            out[f"{b}_vs_{a}"] = {"median": statistics.median(v), "below_1": sum(x < 1 for x in v),
                                  "min": min(v), "max": max(v)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", nargs="+", required=True, choices=ALL_ARMS)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    ARMS[:] = args.arms
    out_path = RESULTS / f"compare_bits_x_s{args.seed}{args.tag}.json"
    joint_admm.joint_admm = wrapper  # tube_compress lo importa al llamarlo
    result = json.loads(out_path.read_text()) if out_path.exists() else {"git": GIT, "seed": args.seed,
                                                                         "arms": args.arms, "by_bits": {}}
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
        cfg = dict(ARM_CFGS["ref"], r=0, cross_seed=args.seed + 21, joint="hw")
        t0 = time.time()
        out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw, **cfg)
        stats = out["layer_stats"]
        assert len(stats) == len(RECORDS)
        summ = summarize(RECORDS)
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
