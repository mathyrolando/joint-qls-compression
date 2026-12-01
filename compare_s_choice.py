#!/usr/bin/env python3
"""
¿El tubo elige S mejor que la magnitud ponderada, con L presente? Por matriz, a 2, 3 y 4 bits (2026-12-01). Mecánica de compare_s.py: 72 matrices, entradas del modelo ORIGINAL, b uniforme por pasada, vara H_w.
La medición vieja (compare_bits_x_s42_tubes.json, 0.978 / 0.935 / 0.900) es sin L.

Brazos, todos con joint_q_free_scale (el cuantizador del método), g = 256, k = 0.25%, S a 4 bits:
  full     el método: tubo r = 16, rho = 0.25% elige L0 y S0                        [b + 0.125 + L + bits de S0]
  mag_L0   la misma L0 y S por magnitud |W - L0|_ij d_j (naive_S, puntaje de Wanda)  [b + 0.125 + L + bits de S]
  mag_L1   L1 del tubo sin S (rho = 0) y S por magnitud sobre W - L1: el tubo solo elige L
Los bits de S de los brazos por magnitud pueden diferir de los de full (se registran).

Predicción (escrita el 12-01 antes de lanzar):
  f(full) / f(mag_L0), mediana: 2 bits 0.97 a 1.00; 3 bits 0.94 a 0.99; 4 bits 0.92 a 0.99 (la ventaja sin L,
  0.978 / 0.935 / 0.900, se achica con L presente porque L ya saca parte de lo que estiraba los intervalos).
  f(full) / f(mag_L1): igual o algo menor que contra mag_L0 (L0 se eligió sabiendo que S0 existía).
  Regla: si con L la mediana contra mag_L1 queda >= 0.99 en los tres anchos, el tubo no rinde para elegir S y la
  conclusión del cap. 7 cambia; si queda <= 0.97 en al menos dos anchos, se sostiene; entre medio, no decide.

Uso (desde la raíz del repositorio):  python compare_s_choice.py [--bits 2 3 4] [--blocks 12] [--tag _smoke]
Escribe results/compare_s_choice_s42<tag>.json después de cada b (retoma los b ya hechos).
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
from compare_s import tube_L_noS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
RANK, L_BITS, SEED = 16, 3, 42
ARMS = ("full", "mag_L0", "mag_L1")
RECORDS = []


def s_bits(S):
    m, n = S.shape
    return sparse_bits(m, n, S, "unstructured", 4, "rowcount", 0)["total"] / (m * n)


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == RANK and groupsize == 256
    t0 = time.time()
    m, n = W.shape
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)
    lb = lowrank_bits(m, n, RANK, L_BITS, "col") / (m * n)
    rec = {"wbits": wbits, "k": k, "f_tube": met.f((Q0 + L0 + S0 - W) * met.d), "bits": {}, "bits_S": {}}

    def arm(name, L, S_init):
        o = joint_q_free_scale(eng, W - L, k, wbits, 256, S_init=S_init)
        rec[f"f_{name}"] = o["f_best"]
        rec[f"stage_{name}"] = o["best_stage"]
        rec["bits_S"][name] = s_bits(o["S"])
        rec["bits"][name] = wbits + 32 / 256 + lb + rec["bits_S"][name]
        return o["S"]

    arm("full", L0, S0)
    Sm = arm("mag_L0", L0, None)
    rec["support_shared_L0"] = ((Sm != 0) & (S0 != 0)).sum().item() / max((S0 != 0).sum().item(), 1)
    L1 = tube_L_noS(eng, wbits).to(W.dtype)
    arm("mag_L1", L1, None)
    rec["seconds"] = time.time() - t0
    RECORDS.append(rec)
    print("mat", (m, n), wbits, {a: round(rec[f"f_full"] / rec[f"f_{a}"], 4) for a in ARMS[1:]},
          {a: round(v, 4) for a, v in rec["bits_S"].items()}, f"{rec['seconds']:.0f} s", flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    return {"W_approx": W.clone(), "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": rec["f_tube"], "joint_f": rec["f_tube"], "joint_phase_f": rec["f_tube"],
            "joint_best_stage": "init", "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None,
            "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs, names):
    out = {"n": len(recs), "bits_mean": {a: statistics.mean(r["bits"][a] for r in recs) for a in ARMS},
           "bits_S_median": {a: statistics.median(r["bits_S"][a] for r in recs) for a in ARMS},
           "support_shared_L0_median": statistics.median(r["support_shared_L0"] for r in recs)}
    for a in ARMS[1:]:
        v = [r["f_full"] / r[f"f_{a}"] for r in recs]
        out[f"full_vs_{a}"] = {"median": statistics.median(v), "below_1": sum(x < 1 for x in v),
                               "min": min(v), "max": max(v),
                               "by_type": {t: statistics.median(x for x, n_ in zip(v, names) if n_ == t)
                                           for t in sorted(set(names))}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out_path = RESULTS / f"compare_s_choice_s{SEED}{args.tag}.json"
    joint_admm.joint_admm = wrapper
    result = json.loads(out_path.read_text()) if out_path.exists() else {"git": GIT, "seed": SEED, "by_bits": {}}
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
    for b in args.bits:
        if str(b) in result["by_bits"]:
            print("ya hecho", b, flush=True)
            continue
        RECORDS.clear()
        set_seed(SEED)
        model = get_opt("facebook/opt-125m")
        model.model.decoder.layers = model.model.decoder.layers[:args.blocks]
        bit_map = {f"{i}.{n}": b for i in range(args.blocks)
                   for n in ("self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.out_proj",
                             "fc1", "fc2")}
        cfg = dict(ARM_CFGS["ref"], cross_seed=SEED + 21, joint="hw")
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
