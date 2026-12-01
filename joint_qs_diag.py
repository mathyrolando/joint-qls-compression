#!/usr/bin/env python3
"""
Diagnóstico del ADMM conjunto de Q + S sin L (joint_qs.py, 2026-11-20).
Arranque por matriz: tubo con r = 0 (solo S por excedente) + ADMM-H en H_w, 3.0 bits con el mapa K-FAC de la referencia,
ρ = 0.25%, bloque en orden, primeros bloques de OPT-125M. Para llegar al punto de partida sin tocar tube.py, se usa el
gancho joint= de tube_compress reemplazando joint_admm.joint_admm por un envoltorio que corre joint_qs y devuelve el
arranque sin cambios (así los bloques siguientes ven lo mismo que la referencia y la comparación es por matriz).

Variantes sobre el mismo arranque: qonly (S fija, control: debe igualar a ADMM-H) y qs (Q y S libres).
Medidas: f de la fase conjunta / f del arranque, f del mejor / f del arranque, y en la última evaluación de la fase
conjunta f al pasar una pieza a factible sobre f de la copia continua.

Uso (desde la raíz del repositorio):  python joint_qs_diag.py [--blocks 2]
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import joint_admm
from joint_qs import joint_qs
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
SEED, BUDGET = 42, 3.0
VARIANTS = [{"name": "qonly", "freeze_S": True}, {"name": "qs"}]
RECORDS = []


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == 0 and float(L0.abs().max()) == 0.0, "el arranque debe ser sin L"
    rec = {"k": k, "wbits": wbits, "variants": {}}
    for v in VARIANTS:
        kw = {kk: x for kk, x in v.items() if kk != "name"}
        out = joint_qs(eng, W, Q0, scale0, zero0, S0, k, wbits, groupsize, **kw)
        rec["variants"][v["name"]] = {kk: out[kk] for kk in (
            "f_init", "f_best", "f_phase", "best_stage", "best_it", "refreshed", "cond", "pairswap", "nnz_S", "history")}
        del out
    RECORDS.append(rec)
    maxq = 2 ** wbits - 1
    K = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    f0 = rec["variants"]["qonly"]["f_init"]
    # Devuelve el arranque tal cual, con las claves que tube_compress espera de joint_admm
    return {"W_approx": Q0 + L0 + S0, "Q": Q0, "L": L0, "S": S0, "Q_idx": K - zero0, "Q_zero": zero0, "Q_scale": scale0,
            "joint_f_init": f0, "joint_f": f0, "joint_phase_f": f0, "joint_best_stage": "init", "joint_best_it": -1,
            "joint_refreshed": None, "joint_cond": None, "joint_pairswap": None, "joint_support_kept": 1.0,
            "joint_history": []}


def summarize(stats):
    out = {}
    for v in VARIANTS:
        rows = []
        for s in stats:
            r = s["qs_variants"][v["name"]]
            last = [h for h in r["history"] if h["stage"] == "joint"][-1]
            fc = last["f_cont"]
            rows.append({"phase": r["f_phase"] / r["f_init"], "best": r["f_best"] / r["f_init"],
                         "stage": r["best_stage"], "cont_vs_init": fc / r["f_init"],
                         **{p: last["parts"][p] / fc for p in ("Q_proj", "S_topk", "S_topk_quant")},
                         "candidate": last["f"] / fc, "Q_cont_dist": last["parts"]["Q_cont_dist"],
                         "S_moved": last["parts"]["S_moved"]})
        sm = {kk: statistics.median(r[kk] for r in rows) for kk in rows[0] if kk != "stage"}
        sm["phase_better"] = sum(r["phase"] < 1 for r in rows)
        sm["best_better"] = sum(r["best"] < 1 for r in rows)
        sm["best_stage"] = {st: sum(r["stage"] == st for r in rows) for st in {r["stage"] for r in rows}}
        sm["n"] = len(rows)
        out[v["name"]] = sm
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
    for s, rec in zip(stats, RECORDS):
        s["qs_variants"] = rec["variants"]
    summ = summarize(stats)
    for name, sm in summ.items():
        print(name, json.dumps(sm), flush=True)
    per_matrix = [{"layer_idx": s["layer_idx"], "layer_name": s["layer_name"], "joint_err_init": s.get("joint_err_init"),
                   "k": rec["k"], "variants": rec["variants"]} for s, rec in zip(stats, RECORDS)]
    path = RESULTS / f"joint_qs_diag_b{BUDGET}_s{SEED}.json"
    path.write_text(json.dumps({"git": GIT, "blocks": args.blocks, "budget": BUDGET, "seed": SEED, "variants": VARIANTS,
                                "seconds": time.time() - t0, "summary": summ, "per_matrix": per_matrix}, indent=2))
    print("escrito", path, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
