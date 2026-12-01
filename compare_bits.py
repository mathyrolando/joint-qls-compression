#!/usr/bin/env python3
"""
Métrica propia por matriz contra bits (2026-11-27).

Pregunta: en la vara H_w y matriz por matriz, ¿v3 (Q + S) gana al tubo y a Q pura con el mismo cuantizador, a 2, 3
y 4 bits? En particular, ¿sacar S rinde más que gastar esos bits en grupos más chicos?

Las 72 matrices de OPT-125M, cada una con las entradas del modelo ORIGINAL (el envoltorio devuelve W sin cambios,
así que ningún bloque ve error de los anteriores). Una pasada por b, con b uniforme. Brazos por matriz:
  actual    tubo r = 0 (S por excedente, k = 0.25%, S a 4 bits) + ADMM-H, g = 256   [b + 0.125 + bits de S]
  v3        joint_qs_v3 (desde S por magnitud), g = 256                               [b + 0.125 + bits de S]
  q256      Q pura con el mismo cuantizador que v3 (ADMM con escala libre, S = 0), g = 256   [b + 0.125]
  q128      lo mismo con g = 128                                                     [b + 0.25]
f = tr(E H_w E^T) de lo que se guardaría (Metric de joint_admm, la misma vara de compare_*).

Predicción (medianas sobre 72):
  1. f(v3) / f(actual): 2 bits 0.70 a 0.85; 3 bits 0.95 a 1.03; 4 bits 0.90 a 1.02.
  2. v3 < q128 (que gasta más bits): en >= 36 de 72 a 2 bits, >= 45 a 3 bits, 35 a 60 a 4 bits.
  3. f(v3) / f(q256): 0.75 a 0.90 a 2 y 3 bits.

Uso (desde la raíz del repositorio):  python compare_bits.py [--bits 2 3 4] [--blocks 12] [--tag _smoke]
Escribe results/compare_bits_s42.json después de cada b (retoma los b ya hechos).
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
from joint_qs_free import admm_h_on
from joint_qs_v3 import joint_qs_v3, project_free, refit_scales_f
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "compare_bits_s42.json"
SEED = 42
RECORDS = []


def s_bits(S):
    m, n = S.shape
    return sparse_bits(m, n, S, "unstructured", 4, "rowcount", 0)["total"] / (m * n)


def q_free_scale(eng, W, wbits, groupsize, alpha_min=0.70, iters=300, eval_every=25, inner=3, percdamp=0.01):
    """El cuantizador de joint_q_free_scale.py (ADMM-Q con la escala y el cero dentro de la proyección, reajuste en
    la vara, arranque y red de seguridad ADMM-H) con S = 0. Misma regla de ρ."""
    maxq = 2 ** wbits - 1
    met = Metric(None, eng.H.float(), W.device, percdamp, col_scale=True)
    d = met.d
    rho0, gamma, rho_every = 0.1, 1.1, 3
    if met.cond > 5e4:
        rho0, gamma = (0.01 if met.cond > 3e5 else 0.05), 1.05
    Q0, s0, z0 = admm_h_on(eng, W, wbits, groupsize, alpha_min)
    sg, zg = s0[:, ::groupsize].clone(), z0[:, ::groupsize].clone()
    best = {"f": met.f((Q0 - W) * d), "stage": "admm_h"}
    f_start = best["f"]

    def consider(Qu, stage):
        fv = met.f((Qu - W) * d)
        if fv < best["f"]:
            best.update(f=fv, stage=stage)

    T = W * d
    DQ, K, sg, zg = project_free(T.clone(), d, sg, zg, maxq, groupsize, inner)
    VQ = torch.zeros_like(W)
    rho = rho0
    for it in range(iters):
        Qc = met.sylvester(met.apply(T) + rho * DQ - VQ, rho)
        DQ, K, sg, zg = project_free(Qc + VQ / rho, d, sg, zg, maxq, groupsize, inner)
        VQ = VQ + rho * (Qc - DQ)
        if (it + 1) % eval_every == 0 or it == iters - 1:
            consider(DQ / d, "joint")
            ref = refit_scales_f(met, d, K, W, groupsize)
            if ref is not None:
                consider(ref[2], "joint_refit")
        if (it + 1) % rho_every == 0:
            rho *= gamma
    return best["f"], f_start, best["stage"]


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == 0 and float(L0.abs().max()) == 0.0 and groupsize == 256
    t0 = time.time()
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)
    f_actual = met.f((Q0 + S0 - W) * met.d)
    o3 = joint_qs_v3(eng, W, k, wbits, groupsize)
    f256, f256_admmh, st256 = q_free_scale(eng, W, wbits, 256)
    f128, f128_admmh, st128 = q_free_scale(eng, W, wbits, 128)
    rec = {"wbits": wbits, "k": k, "f_actual": f_actual, "f_v3": o3["f_best"], "best_stage_v3": o3["best_stage"],
           "f_q256": f256, "f_q256_admmh": f256_admmh, "best_stage_q256": st256,
           "f_q128": f128, "f_q128_admmh": f128_admmh, "best_stage_q128": st128,
           "bits": {"actual": wbits + 32 / 256 + s_bits(S0), "v3": wbits + 32 / 256 + s_bits(o3["S"]),
                    "q256": wbits + 32 / 256, "q128": wbits + 32 / 128},
           "seconds": time.time() - t0}
    RECORDS.append(rec)
    print("mat", tuple(W.shape), {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in rec.items()},
          flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    # W sin cambios: el bloque siguiente ve las entradas del modelo original.
    return {"W_approx": W.clone(), "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": f_actual, "joint_f": f_actual, "joint_phase_f": f_actual, "joint_best_stage": "init",
            "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None, "joint_pairswap": None,
            "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs):
    def med(a, b):
        return statistics.median(r[a] / r[b] for r in recs)
    out = {"n": len(recs),
           "v3_vs_actual": med("f_v3", "f_actual"),
           "v3_vs_q256": med("f_v3", "f_q256"),
           "v3_vs_q128": med("f_v3", "f_q128"),
           "q128_vs_q256": med("f_q128", "f_q256"),
           "v3_below_actual": sum(r["f_v3"] < r["f_actual"] for r in recs),
           "v3_below_q128": sum(r["f_v3"] < r["f_q128"] for r in recs),
           "v3_below_q256": sum(r["f_v3"] < r["f_q256"] for r in recs),
           "bits_mean": {a: statistics.mean(r["bits"][a] for r in recs) for a in ("actual", "v3", "q256", "q128")}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--tag", default="", help="sufijo del JSON (p. ej. _smoke para una prueba corta)")
    args = ap.parse_args()
    global OUT
    OUT = RESULTS / f"compare_bits_s42{args.tag}.json"
    joint_admm.joint_admm = wrapper  # tube_compress lo importa al llamarlo
    result = json.loads(OUT.read_text()) if OUT.exists() else {"git": GIT, "seed": SEED, "by_bits": {}}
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
        cfg = dict(ARM_CFGS["ref"], r=0, cross_seed=SEED + 21, joint="hw")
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
        OUT.write_text(json.dumps(result, indent=2))
        print("escrito", OUT, b, f"{time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
