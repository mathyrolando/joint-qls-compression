#!/usr/bin/env python3
"""
Reparto con cruces, paso 1: guardar los pesos de las versiones del menú (2026-11-23).

Corre la cascada del brazo ref de fisher_alloc.py (tubo uniforme r = 16, rho = 0.25%, mapa K-FAC a 3.0 bits, H_w,
ADMM-H, semilla 42, realización 0) y, en cada matriz, sobre las mismas entradas, cuantiza además cada opción del menú
con grupo libre (fisher_curves_b3.0_s42_g.json) que no está dominada en (bits, Fisher propia de las curvas). Al
modelo se le aplica la opción base (la referencia), así que todas las versiones ven las entradas de la referencia.
Guarda los pesos en fp16 y los bits de cada versión en checkpoints/alloc_cross_versions.pt (no va a git).
Control: bits recalculados iguales a los de las curvas.

Uso (desde la raíz del repositorio):  python alloc_cross_save.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch

import pipeline
from pipeline import DEV, find_sublayers, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from fisher_alloc import CFG
from provenance import GIT

LAB = Path(__file__).resolve().parent
OUT = LAB / "checkpoints" / "alloc_cross_versions.pt"
CURVES = LAB / "results" / "fisher_curves_b3.0_s42_g.json"
SEED, BUDGET = 42, 3.0
_orig_tube = pipeline.tube_compress


def tag(o):
    return (int(o["wbits"]), int(o["r"]), float(o["sparsity"]), int(o.get("g", 256)))


def pareto(opts):
    return [a for a in opts if not any((b["bits"] <= a["bits"] and b["fisher"] < a["fisher"]) or
                                       (b["bits"] < a["bits"] and b["fisher"] <= a["fisher"]) for b in opts)]


def main():
    t0 = time.time()
    curves = json.loads(CURVES.read_text())
    bit_map = curves["bit_map"]
    mats = curves["mats"]
    wanted = {}
    for k, v in mats.items():
        base = next(o for o in v["options"] if o["wbits"] == bit_map[k] and o["r"] == 16 and o["sparsity"] == 0.0025
                    and o.get("g", 256) == 256)
        sel = {tag(o): o for o in pareto(v["options"])}
        sel[tag(base)] = base
        wanted[k] = {"base": tag(base), "opts": sel}
    print("versiones a guardar:", sum(len(w["opts"]) for w in wanted.values()), flush=True)

    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)

    set_seed(SEED)
    model = get_opt("facebook/opt-125m")
    key_of = {}
    for i, layer in enumerate(model.model.decoder.layers):
        for name, lin in find_sublayers(layer).items():
            key_of[id(lin)] = f"{i}.{name}"
    versions = {}

    def wrapper(eng, **kw):
        key = key_of[id(eng.layer)]
        w = wanted[key]
        t1 = time.time()
        res = _orig_tube(eng, **kw)
        assert (kw["wbits"], kw["rank"], kw["sparsity"], kw["groupsize"]) == w["base"], (key, kw)
        out = {}
        for tg, o in w["opts"].items():
            if tg == w["base"]:
                r_ = res
            else:
                kw2 = dict(kw, wbits=tg[0], rank=tg[1], sparsity=tg[2], groupsize=tg[3])
                r_ = _orig_tube(eng, **kw2)
            out[tg] = {"W": r_["W_approx"].half().cpu(), "bits": r_["bits"], "bits_curves": o["bits"],
                       "fisher_curves": o["fisher"]}
        versions[key] = {"base": w["base"], "opts": out}
        print(f"{key}: {len(out)} versiones, {time.time() - t1:.0f} s (total {time.time() - t0:.0f} s)", flush=True)
        return res

    pipeline.tube_compress = wrapper
    cfg = dict(CFG, token_weights=tokw)
    out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, **cfg)
    pipeline.tube_compress = _orig_tube
    db = [abs(v["bits"] - v["bits_curves"]) for m in versions.values() for v in m["opts"].values()]
    print("control bits: máx |bits - curvas| =", max(db), flush=True)
    torch.save({"git": GIT, "versions": versions, "ref_bits": out["avg_effective_bits"], "bit_map": bit_map,
                "p": {k: v["p"] for k, v in mats.items()}, "seconds": time.time() - t0}, OUT)
    print("guardado", OUT, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
