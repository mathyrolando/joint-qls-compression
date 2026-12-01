#!/usr/bin/env python3
"""
Lo mismo que fisher_v3.py, con la muestra por token de VALIDACIÓN en lugar de la de calibración (2026-11-21).
 Separa la explicación 3 (sobreajuste a la calibración) de la 4 (interacción entre capas).

La muestra por token (X, G) la arma pipeline.cross_layer_B con las primeras 32 secuencias de la calibración. Acá se
reemplaza en memoria pipeline.cross_layer_B por un envoltorio que le pasa las primeras 32 ventanas de 2048 tokens de
WikiText-2 validación (las 16 primeras son las de la KL val). La muestra solo se usa para medir la Fisher: ADMM-H, el
tubo y v3 no la usan, así que f en H_w por matriz tiene que salir igual que en fisher_v3 (control de que la cascada
es la misma).

Las 72 matrices de OPT-125M, en la cascada del brazo actual sin L (tubo r = 0 + ADMM-H, mapa K-FAC a 3.0 bits, semilla
42). En cada matriz, sobre las mismas entradas, se calcula también v3 (joint_qs_v3) y se mide para los dos:
  f      error en la vara H_w (la que minimizan los dos)
  fisher Fisher exacta por token, sum_t (g_t^T E x_t)^2 / T, con la muestra por token del original (32 secuencias,
         la del costo del reparto; alternate.fisher_obj)
Al modelo se le devuelve el brazo actual (las capas siguientes ven la cascada de la referencia). Resumen: parte del
daño previsto (suma de la Fisher) por bits asignados, cociente v3 / actual por bits y suma total de cada brazo.

Uso (desde la raíz del repositorio):  python fisher_v3_val.py
"""
from __future__ import annotations
import json
import statistics
import time
from pathlib import Path

import torch

import joint_admm
import pipeline
from test_shift import get_wikitext2_val
from alternate import fisher_obj
from joint_qs_v3 import joint_qs_v3
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
SEED, BUDGET = 42, 3.0
RECORDS = []


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, tokens=None, **_):
    assert rank == 0 and tokens is not None
    tk = {kk: v.to(W.device) for kk, v in tokens.items()}
    o3 = joint_qs_v3(eng, W, k, wbits, groupsize)
    met = o3["metric"]
    E_act = Q0 + S0 - W
    E_v3 = o3["Q"] + o3["S"] - W
    rec = {"wbits": wbits, "f_actual": met.f(E_act * met.d), "f_v3": o3["f_best"],
           "fisher_actual": fisher_obj(E_act, tk), "fisher_v3": fisher_obj(E_v3, tk)}
    RECORDS.append(rec)
    print("fisher", tuple(W.shape), {kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in rec.items()},
          flush=True)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    return {"W_approx": Q0 + L0 + S0, "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": rec["f_actual"], "joint_f": rec["f_actual"], "joint_phase_f": rec["f_actual"],
            "joint_best_stage": "init", "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None,
            "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


def summarize(recs):
    out = {"n": len(recs)}
    tot_a = sum(r["fisher_actual"] for r in recs)
    tot_v = sum(r["fisher_v3"] for r in recs)
    out["fisher_sum_actual"], out["fisher_sum_v3"], out["fisher_sum_ratio"] = tot_a, tot_v, tot_v / tot_a
    out["fisher_ratio_median"] = statistics.median(r["fisher_v3"] / r["fisher_actual"] for r in recs)
    out["f_ratio_median"] = statistics.median(r["f_v3"] / r["f_actual"] for r in recs)
    out["by_bits"] = {}
    for b in sorted({r["wbits"] for r in recs}):
        sub = [r for r in recs if r["wbits"] == b]
        out["by_bits"][b] = {
            "n": len(sub),
            "share_of_fisher_actual": sum(r["fisher_actual"] for r in sub) / tot_a,
            "fisher_sum_actual": sum(r["fisher_actual"] for r in sub),
            "fisher_sum_v3": sum(r["fisher_v3"] for r in sub),
            "fisher_ratio_median": statistics.median(r["fisher_v3"] / r["fisher_actual"] for r in sub),
            "f_ratio_median": statistics.median(r["f_v3"] / r["f_actual"] for r in sub),
        }
    return out


def main():
    joint_admm.joint_admm = wrapper  # tube_compress lo importa al llamarlo
    valenc = get_wikitext2_val("facebook/opt-125m")
    val_batches = [(valenc.input_ids[:, i * 2048:(i + 1) * 2048],) for i in range(32)]
    orig_clb = pipeline.cross_layer_B

    def clb_val(ref, lins, W0, cur_W, targets, batches, dev, seed, seqlen, tokens=False):
        assert len(batches) == 32
        return orig_clb(ref, lins, W0, cur_W, targets, val_batches, dev, seed, seqlen, tokens=tokens)
    pipeline.cross_layer_B = clb_val
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
    set_seed(SEED)
    model = get_opt("facebook/opt-125m")
    cfg = dict(ARM_CFGS["ref"], r=0, cross_seed=SEED + 21, joint="hw", alt_fisher="token")
    t0 = time.time()
    out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw, **cfg)
    stats = out["layer_stats"]
    assert len(stats) == len(RECORDS)
    summ = summarize(RECORDS)
    print("summary", json.dumps(summ), flush=True)
    per_matrix = [{"layer_idx": s["layer_idx"], "layer_name": s["layer_name"], **rec} for s, rec in zip(stats, RECORDS)]
    path = RESULTS / f"fisher_v3_val_b{BUDGET}_s{SEED}.json"
    path.write_text(json.dumps({"git": GIT, "budget": BUDGET, "seed": SEED, "seconds": time.time() - t0,
                                "summary": summ, "per_matrix": per_matrix}, indent=2))
    print("escrito", path, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
