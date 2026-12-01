#!/usr/bin/env python3
"""
¿El error de nuestra Q tiene estructura de bajo rango? (2026-12-01). Rehace la prueba de
test_spectrum.py (GPTQ, H, g = 64, sin git) con el cuantizador del método y la vara H_w. Mecánica de compare_best.py:
72 matrices, entradas del modelo ORIGINAL (el envoltorio devuelve W sin cambios), b uniforme por pasada.

Errores E por matriz:
  q128     Q pura con el cuantizador del método (joint_q_free_scale con S = 0), g = 128
  gptq     GPTQ con búsqueda de escala (run_triad_quant_only) en H_w, g = 128 (control contra la prueba vieja)
  method   residuo del método completo, W - Q - L - S (tubo r = 16 + joint_q_free_scale, g = 256)
Para cada E:
  (a) fracción de energía de M = E U^{-1} (U = chol(H^{-1}) superior, como test_spectrum) en las r mayores
      direcciones, contra 5 nulos con signos al azar; r = 4, 8, 16, 32
  (b) c* = bits ahorrados / (r (m + n) / (m n)), con la pendiente de f por bit del mismo cuantizador (b -> b + 1;
      para method se usa la de q128)
  (c) L correctora de rango 16 en la vara H, factores a 3 bits con escala por columna (quantize_lowrank_factors,
      'hessian', como el tubo): f(E - L_q) / f(E) contra exp(-pendiente * bits de L). win_ratio > 1 = la
      corrección rinde más que gastar sus bits en Q.

Predicción (escrita el 12-01 antes de lanzar):
  control gptq: cociente r = 16 con mediana 0.99 a 1.04 en los tres anchos
  q128: mediana 1.00 a 1.08, ninguna matriz > 1.15;  method: mediana 1.00 a 1.08
  (c): en la mediana pierde (win_ratio < 1) en los tres anchos y los tres errores; gana en <= 15 de 72

Uso (desde la raíz del repositorio):  python spectrum_method.py [--bits 2 3 4] [--blocks 12] [--tag _smoke]
Escribe results/spectrum_method_s42<tag>.json después de cada b (retoma los b ya hechos).
"""
from __future__ import annotations
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

import joint_admm
from engine import lowrank_bits, quantize_lowrank_factors
from joint_admm import Metric
from joint_q_free_scale import joint_q_free_scale
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
RANK, L_BITS, SEED = 16, 3, 42
RANKS = (4, 8, 16, 32)
N_NULL = 5
ERRS = ("q128", "gptq", "method")
RECORDS = []


def whiten(eng):
    L_H, _ = eng.get_cholesky()
    U = torch.linalg.cholesky(torch.cholesky_inverse(L_H), upper=True)
    return L_H, U


def spectrum(E, U):
    M = torch.linalg.solve_triangular(U, E.float(), upper=True, left=False)
    sv2 = torch.linalg.svdvals(M).pow(2)
    cum = sv2.cumsum(0) / sv2.sum()
    nulls = []
    for _ in range(N_NULL):
        sg = torch.randint(0, 2, M.shape, device=M.device, dtype=M.dtype) * 2 - 1
        nv = torch.linalg.svdvals(M * sg).pow(2)
        nulls.append(nv.cumsum(0) / nv.sum())
    nulls = torch.stack(nulls)
    return {str(r): {"captured": cum[r - 1].item(), "null_mean": nulls[:, r - 1].mean().item(),
                     "ratio": cum[r - 1].item() / nulls[:, r - 1].mean().item()} for r in RANKS}


def corrector(E, L_H, H, f):
    """Mejor L de rango 16 en la vara H (SVD de E L_H), factores a 3 bits como el tubo. Devuelve f(E - L_q)."""
    Ef = E.float()
    Uu, Sv, Vh = torch.linalg.svd(Ef @ L_H, full_matrices=False)
    root = Sv[:RANK].sqrt()
    U_c = Uu[:, :RANK] * root
    V_c = torch.linalg.solve_triangular(L_H.t(), Vh[:RANK].t(), upper=True) * root  # L_H^{-T} V_r
    U_q, V_q = quantize_lowrank_factors(U_c, V_c, H, L_BITS, scale_dim="col", method="hessian")
    return f(Ef - U_q @ V_q.t()), f(Ef - U_c @ V_c.t())


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == RANK and groupsize == 256
    t0 = time.time()
    m, n = W.shape
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)

    def f(E):
        return met.f(E.float() * met.d)

    Z = torch.zeros_like(W)
    E, fb1 = {}, {}
    o = joint_q_free_scale(eng, W, k, wbits, 128, S_init=Z)
    E["q128"] = W - o["Q"]
    fb1["q128"] = joint_q_free_scale(eng, W, k, wbits + 1, 128, S_init=Z)["f_best"]
    E["gptq"] = W - eng.run_triad_quant_only(wbits=wbits, groupsize=128)["W_approx"].to(W.dtype)
    fb1["gptq"] = f(W - eng.run_triad_quant_only(wbits=wbits + 1, groupsize=128)["W_approx"].to(W.dtype))
    o = joint_q_free_scale(eng, W - L0, k, wbits, 256, S_init=S0)
    E["method"] = W - o["Q"] - L0 - S0
    L_H, U = whiten(eng)
    lb = lowrank_bits(m, n, RANK, L_BITS, "col") / (m * n)
    rec = {"wbits": wbits, "bits_L": lb}
    for name in ERRS:
        fe = f(E[name])
        slope = math.log(fe / fb1[name]) if name != "method" else rec["q128"]["slope"]
        spec = spectrum(E[name], U)
        for r in RANKS:
            s = spec[str(r)]
            fr = r * (m + n) / (m * n)
            s["c_star"] = -math.log(max(1 - s["captured"], 1e-12)) / slope / fr
            s["c_star_null"] = -math.log(max(1 - s["null_mean"], 1e-12)) / slope / fr
        f_lq, f_lc = corrector(E[name], L_H, eng.H.float(), f)
        rec[name] = {"f": fe, "slope": slope, "spec": spec, "corr_q": f_lq / fe, "corr_cont": f_lc / fe,
                     "win_ratio": math.log(fe / f_lq) / (slope * lb)}
    rec["seconds"] = time.time() - t0
    RECORDS.append(rec)
    print("mat", (m, n), wbits, {nm: (round(rec[nm]["spec"]["16"]["ratio"], 4), round(rec[nm]["corr_q"], 4),
                                     round(rec[nm]["win_ratio"], 3)) for nm in ERRS},
          f"{rec['seconds']:.0f} s", flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    return {"W_approx": W.clone(), "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": 0.0, "joint_f": 0.0, "joint_phase_f": 0.0,
            "joint_best_stage": "init", "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None,
            "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs, names):
    out = {"n": len(recs)}
    for nm in ERRS:
        r16 = [r[nm]["spec"]["16"]["ratio"] for r in recs]
        win = [r[nm]["win_ratio"] for r in recs]
        out[nm] = {"ratio16": {"median": statistics.median(r16), "min": min(r16), "max": max(r16),
                               "above_1.15": sum(x > 1.15 for x in r16)},
                   "ratio_median_by_rank": {str(k): statistics.median(r[nm]["spec"][str(k)]["ratio"] for r in recs)
                                            for k in RANKS},
                   "c_star16_median": statistics.median(r[nm]["spec"]["16"]["c_star"] for r in recs),
                   "c_star16_above_3": sum(r[nm]["spec"]["16"]["c_star"] > 3 for r in recs),
                   "slope_median": statistics.median(r[nm]["slope"] for r in recs),
                   "corr_q_median": statistics.median(r[nm]["corr_q"] for r in recs),
                   "corr_cont_median": statistics.median(r[nm]["corr_cont"] for r in recs),
                   "win_ratio": {"median": statistics.median(win), "wins": sum(x > 1 for x in win)},
                   "ratio16_by_type": {t: statistics.median(r[nm]["spec"]["16"]["ratio"]
                                                            for r, n_ in zip(recs, names) if n_ == t)
                                       for t in sorted(set(names))}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out_path = RESULTS / f"spectrum_method_s{SEED}{args.tag}.json"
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
