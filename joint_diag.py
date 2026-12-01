#!/usr/bin/env python3
"""
Diagnóstico: ¿por qué la fase conjunta del ADMM de Q + L + S (joint_admm.py) no le gana a tubo + ADMM-H?
(2026-11-19, después de joint_cascade: la fase conjunta no ganó en ninguna de 72 matrices.)

Todo con la vara H_w (la de ADMM-H), sin cascada: los primeros bloques de OPT-125M comprimidos como la referencia de
joint_cascade.py (tubo + ADMM-H, 3.0 bits con el mapa K-FAC, r = 16, rho = 0.25%), y sobre el mismo punto de partida
de cada matriz se corren estas variantes de joint_admm:

  orig            la versión de joint_cascade (sin escalado, ρ0 = 0.1 x 1.1 por iteración, sin pares, desde Q0)
  orig_qonly      lo mismo con L y S fijas (solo Q)
  orig_rho10      orig con ρ0 = 10 (no se aleja del arranque)                                      -> causa 2
  admmq_qonly     con lo que tiene ADMM-H (escalado diagonal, ρ de ADMM-Q, pares, desde W - L - S),
                  L y S fijas. Control: debe igualar a ADMM-H                                       -> causa 1
  admmq_joint     lo mismo con L y S libres                                                         -> causa 1
  admmq_joint_q0  admmq_joint arrancando la copia continua en Q0                                    -> causa 2

Por variante y matriz: f de la fase conjunta (mejor candidato factible de esa fase, sin contar el arranque ni el
ajuste final) sobre f del arranque, y la brecha entre f de la copia continua y f del candidato factible  -> causa 3.

--parts (11-20): solo admmq_joint y admmq_qonly, y en cada evaluación de la fase conjunta f al cambiar una sola
pieza de la copia continua por su versión factible (Q a la grilla, S al top-k, S al top-k cuantizada, L cuantizada)
y la cadena Q -> + S top-k -> + L cuantizada. Separa de dónde sale la brecha de proyección.

Uso (desde la raíz del repositorio):  python joint_diag.py [--blocks 2] [--parts]
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
SEED, BUDGET = 42, 3.0
VARIANTS = [
    {"name": "orig"},
    {"name": "orig_qonly", "freeze_LS": True},
    {"name": "orig_rho10", "rho0": 10.0},
    {"name": "admmq_qonly", "style": "admmq", "start": "target", "freeze_LS": True},
    {"name": "admmq_joint", "style": "admmq", "start": "target"},
    {"name": "admmq_joint_q0", "style": "admmq", "start": "q0"},
]


PARTS = ["Q_proj", "S_topk", "S_topk_quant", "L_quant", "Q_proj_S_topk", "Q_proj_S_topk_L_quant"]


def summarize_parts(stats, variants):
    """Cociente contra f de la copia continua en la última evaluación de la fase conjunta, mediana por matriz."""
    out = {}
    for v in variants:
        rows = []
        for s in stats:
            jv = next(x for x in s["joint_variants"] if x["name"] == v["name"])
            last = [x for x in jv["joint_history"] if x.get("stage") == "joint" and "parts" in x][-1]
            fc = last["f_cont"]
            rows.append({**{p: last["parts"][p] / fc for p in PARTS}, "candidate": last["f"] / fc,
                         "Q_cont_dist": last["parts"]["Q_cont_dist"], "S_cont_dist": last["parts"]["S_cont_dist"]})
        out[v["name"]] = {kk: statistics.median(r[kk] for r in rows) for kk in rows[0]}
        out[v["name"]]["per_matrix"] = rows
    return out


def summarize(stats, variants=VARIANTS):
    out = {}
    for v in variants:
        rows = []
        for s in stats:
            jv = next(x for x in s["joint_variants"] if x["name"] == v["name"])
            h = [x for x in jv["joint_history"] if x.get("stage") == "joint"]
            last = h[-1]
            rows.append({"phase": jv["joint_phase_f"] / jv["joint_f_init"], "best": jv["joint_f"] / jv["joint_f_init"],
                         "stage": jv["joint_best_stage"],
                         "gap": last["f"] / last["f_cont"] if last.get("f_cont") else None,
                         "cont_vs_init": last["f_cont"] / jv["joint_f_init"] if last.get("f_cont") else None})
        out[v["name"]] = {
            "n": len(rows),
            "phase_better": sum(r["phase"] < 1 for r in rows),
            "phase_ratio_median": statistics.median(r["phase"] for r in rows),
            "phase_ratio_min": min(r["phase"] for r in rows),
            "best_ratio_median": statistics.median(r["best"] for r in rows),
            "best_stage": {st: sum(r["stage"] == st for r in rows) for st in {r["stage"] for r in rows}},
            "proj_gap_median": statistics.median(r["gap"] for r in rows if r["gap"]),
            "cont_vs_init_median": statistics.median(r["cont_vs_init"] for r in rows if r["cont_vs_init"]),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--parts", action="store_true")
    args = ap.parse_args()
    variants = VARIANTS
    if args.parts:
        variants = [dict(v, trace_parts=True) for v in VARIANTS if v["name"] in ("admmq_qonly", "admmq_joint")]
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
    cfg = dict(ARM_CFGS["ref"], cross_seed=SEED + 21, joint="hw", joint_variants=variants)
    t0 = time.time()
    out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw, **cfg)
    stats = out["layer_stats"]
    summ = summarize(stats, variants)
    for name, sm in summ.items():
        print(name, json.dumps(sm), flush=True)
    if args.parts:
        summ["parts"] = summarize_parts(stats, variants)
        for name, sm in summ["parts"].items():
            print("parts", name, json.dumps({kk: v for kk, v in sm.items() if kk != "per_matrix"}), flush=True)
    per_matrix = [{"layer_idx": s["layer_idx"], "layer_name": s["layer_name"], "joint_err_init": s["joint_err_init"],
                   "variants": s["joint_variants"]} for s in stats]
    path = RESULTS / f"joint_diag_b{BUDGET}_s{SEED}{'_parts' if args.parts else ''}.json"
    path.write_text(json.dumps({"git": GIT, "blocks": args.blocks, "budget": BUDGET, "seed": SEED,
                                "variants": variants, "seconds": time.time() - t0, "summary": summ,
                                "per_matrix": per_matrix}, indent=2))
    print("escrito", path, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
