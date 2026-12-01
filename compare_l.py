#!/usr/bin/env python3
"""
¿Paga L con el método (v3)? Por matriz, a 2, 3 y 4 bits (2026-11-30). Misma mecánica que
compare_bits_x.py: 72 matrices, entradas del modelo ORIGINAL (el envoltorio devuelve W sin cambios), b uniforme por
pasada, vara H_w (Metric de joint_admm, amortiguada y normalizada).

Dos preguntas, las dos formas estándar de L, medidas con el método y no con el tubo:

B1, L previa. L de rango r sacada antes de cuantizar con la SVD ponderada por la vara (proposición de la SVD
ponderada: L* = SVD_r(W L_H) L_H^{-1}, con H̄ = L_H L_H^T), factores cuantizados a 3 bits como en el tubo
(quantize_lowrank_factors, method="hessian", escalas por columna), y v3 sobre W - L. Brazos:
  v3      joint_qs_v3, g = 256                              [b + 0.125 + bits de S]
  lv3     L previa + joint_qs_v3 sobre W - L, g = 256       [b + 0.125 + bits de S + bits de L]
  v3_192  joint_qs_v3, g = 192                              [b + 0.167 + bits de S]
  v3_128  joint_qs_v3, g = 128                              [b + 0.25 + bits de S]
Con r = 16 y factores de 3 bits, L cuesta 0.127 bits por peso en las matrices de 768 x 768 y 0.079 en fc1 y fc2,
así que v3_128 gasta casi lo mismo que lv3 en las cuadradas (0.250 contra 0.252 de metadatos más L) y v3_192 menos
que lv3 en fc1 y fc2 (0.167 contra 0.204). Los brazos con grupos más chicos son la forma de darle al método sin L
los bits que gasta L.

B2, L como corrector. ¿El error del método, E = W - Q - S de v3 con g = 256, tiene estructura de bajo rango en la
vara? Fracción de la energía de M = E L_H capturada por las r mayores direcciones singulares, contra un nulo que
cambia al azar el signo de cada entrada de M (conserva magnitudes, destruye coherencia; 5 sorteos), como en el cap. 7
con GPTQ. Se mide para r en {4, 8, 16, 32}.

Uso (desde la raíz del repositorio):  python compare_l.py [--seed 42] [--bits 2 3 4] [--rank 16] [--blocks 12] [--tag ...]
Escribe results/compare_l_s<seed><tag>.json después de cada b (retoma los b ya hechos).
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import joint_admm
from engine import sparse_bits, lowrank_bits, quantize_lowrank_factors
from joint_admm import Metric
from joint_qs_v3 import joint_qs_v3
from joint_q_free_scale import joint_q_free_scale
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
ARMS = ["v3", "lv3", "v3_192", "v3_128"]
RANKS_B2 = (4, 8, 16, 32)
N_NULL = 5
RECORDS = []
CONF = {"rank": 16, "l_bits": 3, "seed": 42, "variant": "v3"}
# --variant frozen (11-30): todos los brazos con el método de S fija (joint_q_free_scale: S por magnitud elegida
# una vez, el ADMM solo optimiza Q). Las claves siguen llamándose v3, lv3, v3_192, v3_128.
QFUN = {"v3": joint_qs_v3, "frozen": joint_q_free_scale, "tube": joint_q_free_scale}
# --variant tube (11-30): S elegida por el tubo y fija, Q con el cuantizador de S fija (joint_q_free_scale).
#   v3      S del tubo sin L (la S0 que llega del pipeline, tubo r = 0, g = 256), g = 256
#   v3_192, v3_128  la misma S, grupos más chicos
#   lv3     (a) L y S del tubo con rango 16 (L a 3 bits), Q sobre W - L con esa S
#   lsvd    (b) L de la SVD ponderada (3 bits), S del tubo r = 0 sobre W - L, Q sobre W - L con esa S
#   B2 sobre el error de v3.


def quant(eng, W, k, wbits, g, S=None):
    if CONF["variant"] == "tube":
        assert S is not None
        return joint_q_free_scale(eng, W, k, wbits, g, S_init=S)
    return QFUN[CONF["variant"]](eng, W, k, wbits, g)


def tube_S_L(eng, Wt, wbits, rank):
    """L y S del tubo (config de la tesis, ADMM-H adentro solo para cerrar el tubo) sobre la matriz Wt."""
    from tube import tube_compress
    W0 = eng.W_orig
    eng.W_orig = Wt.float()
    try:
        r = tube_compress(eng, wbits=wbits, rank=rank, sparsity=0.0025, groupsize=256, l_bits=3, s_val_bits=4,
                          s_index="rowcount", alpha_min=0.70, quantizer="admm_h", grid="search")
    finally:
        eng.W_orig = W0
    return r["L_q"].to(Wt.dtype), r["S_q"].to(Wt.dtype)


def s_bits(S):
    m, n = S.shape
    return sparse_bits(m, n, S, "unstructured", 4, "rowcount", 0)["total"] / (m * n)


def weighted_lowrank(W, met, r, l_bits, Hbar):
    """L* = SVD_r(W L_H) L_H^{-1} con L_H = D Hh (H̄ = D met.H D, met.H = Hh Hh), factores a l_bits bits."""
    d = met.d
    M = (W * d) @ met.Hh  # W L_H
    U, s, Vh = torch.linalg.svd(M, full_matrices=False)
    root = s[:r].sqrt()
    U_c = U[:, :r] * root
    V_c = (met.Hih @ Vh[:r].t()) / d.unsqueeze(1) * root  # L_H^{-T} V_r sqrt(s)
    L_c = U_c @ V_c.t()
    U_q, V_q = quantize_lowrank_factors(U_c, V_c, Hbar, l_bits, scale_dim="col", method="hessian")
    L_q = U_q @ V_q.t()
    return L_c, L_q


def spectrum(E, met, gen):
    """Fracción de energía de M = E L_H en las r mayores direcciones, para M y para el nulo de signos."""
    M = (E * met.d) @ met.Hh
    tot = float((M * M).sum())

    def frac(X):
        sv = torch.linalg.svdvals(X) ** 2
        return {str(r): float(sv[:r].sum()) / tot for r in RANKS_B2}, float(sv[0])

    cap, s1 = frac(M)
    nulls = []
    for _ in range(N_NULL):
        sign = torch.randint(0, 2, M.shape, generator=gen, device="cpu").to(M.device, M.dtype) * 2 - 1
        nulls.append(frac(M * sign))
    null_mean = {str(r): statistics.mean(n[0][str(r)] for n in nulls) for r in RANKS_B2}
    s1_null = statistics.mean(n[1] for n in nulls)
    return {"captured": cap, "null_mean": null_mean,
            "ratio": {str(r): cap[str(r)] / null_mean[str(r)] for r in RANKS_B2}, "sigma1_over_null": s1 / s1_null}


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == 0 and float(L0.abs().max()) == 0.0 and groupsize == 256
    t0 = time.time()
    m, n = W.shape
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)
    Hbar = met.H * torch.outer(met.d, met.d)  # vara amortiguada y normalizada, coordenadas originales
    rec = {"wbits": wbits, "k": k, "bits": {}}
    # v3, g = 256 (y B2 sobre su error)
    tube = CONF["variant"] == "tube"
    o = quant(eng, W, k, wbits, 256, S=S0 if tube else None)
    rec.update(f_v3=o["f_best"], best_stage_v3=o["best_stage"])
    rec["bits"]["v3"] = wbits + 32 / 256 + s_bits(o["S"])
    gen = torch.Generator().manual_seed(CONF["seed"] * 1000 + len(RECORDS))
    rec["b2"] = spectrum(W - o["Q"] - o["S"], met, gen)
    # L previa + v3 sobre W - L
    r = CONF["rank"]
    L_c, L_q = weighted_lowrank(W, met, r, CONF["l_bits"], Hbar)
    if tube:
        # (b) SVD ponderada + S del tubo sobre W - L
        _, S_b = tube_S_L(eng, W - L_q, wbits, 0)
        o = quant(eng, W - L_q, k, wbits, 256, S=S_b)
        rec.update(f_lsvd=o["f_best"], best_stage_lsvd=o["best_stage"])
        rec["bits"]["lsvd"] = wbits + 32 / 256 + s_bits(S_b) + lowrank_bits(m, n, r, CONF["l_bits"], "col") / (m * n)
        # (a) L y S del tubo con rango r
        L_a, S_a = tube_S_L(eng, W, wbits, r)
    o = quant(eng, W - (L_a if tube else L_q), k, wbits, 256, S=S_a if tube else None)
    rec.update(f_lv3=o["f_best"], best_stage_lv3=o["best_stage"],
               l_energy=met.f(L_c * met.d) / met.f(W * met.d),           # fracción de W (en la vara) que es L
               l_quant_loss=met.f((L_c - L_q) * met.d) / met.f(W * met.d))  # lo que se pierde al cuantizar L
    rec["bits"]["lv3"] = wbits + 32 / 256 + s_bits(o["S"]) + lowrank_bits(m, n, r, CONF["l_bits"], "col") / (m * n)
    # Método sin L con grupos más chicos
    for g in (192, 128):
        o = quant(eng, W, k, wbits, g, S=S0 if tube else None)
        rec.update({f"f_v3_{g}": o["f_best"], f"best_stage_v3_{g}": o["best_stage"]})
        rec["bits"][f"v3_{g}"] = wbits + 32 / g + s_bits(o["S"])
    rec["seconds"] = time.time() - t0
    RECORDS.append(rec)
    print("mat", (m, n), {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "b2"},
          "b2 r16", round(rec["b2"]["ratio"]["16"], 4), flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    # W sin cambios: el bloque siguiente ve las entradas del modelo original.
    return {"W_approx": W.clone(), "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": rec["f_v3"], "joint_f": rec["f_v3"], "joint_phase_f": rec["f_v3"],
            "joint_best_stage": "init", "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None,
            "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs, names):
    out = {"n": len(recs), "bits_mean": {a: statistics.mean(r["bits"][a] for r in recs) for a in ARMS}}
    pairs = [("v3", "lv3"), ("v3_192", "lv3"), ("v3_128", "lv3"), ("v3", "v3_192"), ("v3", "v3_128")]
    if "lsvd" in ARMS:
        pairs += [("v3", "lsvd"), ("v3_192", "lsvd"), ("v3_128", "lsvd"), ("lv3", "lsvd")]
    for a, b in pairs:
        v = [r[f"f_{b}"] / r[f"f_{a}"] for r in recs]
        out[f"{b}_vs_{a}"] = {"median": statistics.median(v), "below_1": sum(x < 1 for x in v),
                              "min": min(v), "max": max(v)}
    # Por tipo de matriz (las cuadradas y fc1/fc2 tienen costos de L distintos)
    by_type = {}
    for t in sorted(set(names)):
        idx = [i for i, nm in enumerate(names) if nm == t]
        by_type[t] = {f"lv3_vs_{a}": statistics.median(recs[i]["f_lv3"] / recs[i][f"f_{a}"] for i in idx)
                      for a in ("v3", "v3_192", "v3_128")}
        if "lsvd" in ARMS:
            by_type[t].update({f"lsvd_vs_{a}": statistics.median(recs[i]["f_lsvd"] / recs[i][f"f_{a}"] for i in idx)
                               for a in ("v3", "v3_192", "v3_128")})
        by_type[t]["bits_L"] = statistics.mean(recs[i]["bits"]["lv3"] - recs[i]["bits"]["v3"] for i in idx)
    out["by_type"] = by_type
    out["b2_ratio_median"] = {r: statistics.median(x["b2"]["ratio"][r] for x in recs) for x in recs[:1]
                              for r in x["b2"]["ratio"]}
    out["b2_ratio_range"] = {r: [min(x["b2"]["ratio"][r] for x in recs), max(x["b2"]["ratio"][r] for x in recs)]
                             for r in recs[0]["b2"]["ratio"]}
    out["l_energy_median"] = statistics.median(r["l_energy"] for r in recs)
    out["l_quant_loss_median"] = statistics.median(r["l_quant_loss"] for r in recs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--tag", default="")
    ap.add_argument("--variant", default="v3", choices=tuple(QFUN))
    args = ap.parse_args()
    CONF.update(rank=args.rank, seed=args.seed, variant=args.variant)
    if args.variant == "tube":
        ARMS.append("lsvd")
    out_path = RESULTS / f"compare_l_s{args.seed}{args.tag}.json"
    joint_admm.joint_admm = wrapper  # tube_compress lo importa al llamarlo
    result = json.loads(out_path.read_text()) if out_path.exists() else {"git": GIT, "seed": args.seed,
                                                                         "conf": dict(CONF), "by_bits": {}}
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
