#!/usr/bin/env python3
"""
Diagnóstico de la cascada de v3, paso 5 (2026-11-22). Pesos de diag_save.py.

¿La KL del modelo cuantizado entero la predice el segundo orden en el original CON los cruces entre matrices?
En el original (p = q) la hessiana de la KL es exactamente la de Gauss-Newton, así que
  KL(W0 + E) ≈ (1/T) sum_t 1/2 dz_t^T (diag(p_t) - p_t p_t^T) dz_t,   dz_t = J_t E  (derivada direccional de los logits)
con E = todas las matrices perturbadas a la vez (incluye los cruces entre matrices que la suma por matriz no ve). Se
calcula exacto por token con jvp (sin muestrear etiquetas), sobre las 16 ventanas de la KL val, para actual, v3 y hybrid
completos y por mitades (bloques 0 a 5, 6 a 11). Se compara con la KL medida (diag_swap) y con la suma de las KL de
cada matriz sola.
  Si GN total ≈ KL medida: la interacción es de segundo orden (cruces entre matrices) y se puede meter en el objetivo.
  Si GN total predice v3 mejor y la KL medida no: lo que falta es de orden mayor (el modelo deja el régimen cuadrático).

Uso (desde la raíz del repositorio):  python diag_gn_total.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch
from torch.func import functional_call, jvp

from pipeline import DEV, find_sublayers, get_opt
from test_shift import get_wikitext2_val
from provenance import GIT

LAB = Path(__file__).resolve().parent
OUT = LAB / "results" / "diag_gn_total_b3.0_s42.json"
N_EVAL, SEQ = 16, 2048


def main():
    t0 = time.time()
    saved = torch.load(LAB / "checkpoints" / "diag_weights.pt", weights_only=False)
    model = get_opt("facebook/opt-125m").float().to(DEV).eval()
    params = {n: p.detach() for n, p in model.named_parameters()}
    pname = {}
    for i, layer in enumerate(model.model.decoder.layers):
        for name, _ in find_sublayers(layer).items():
            pname[(i, name)] = f"model.decoder.layers.{i}.{name}.weight"
    keys = list(pname)
    cfgs = {}
    for a in ("actual", "v3", "hybrid"):
        for tag, sel in (("full", lambda k: True), ("b0-5", lambda k: k[0] < 6), ("b6-11", lambda k: k[0] >= 6)):
            cfgs[f"{a}|{tag}"] = {k: saved[a][k] for k in keys if sel(k)}

    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    gn = {n: 0.0 for n in cfgs}
    ntok = 0
    with torch.no_grad():
        for bi, b in enumerate(batches):
            for n, sel in cfgs.items():
                tang = {pn: torch.zeros_like(p) for pn, p in params.items()}
                for k, w in sel.items():
                    tang[pname[k]] = w.to(DEV).float() - params[pname[k]]

                def f(ps):
                    return functional_call(model, ps, (b,)).logits.float()
                logits, dz = jvp(f, (params,), (tang,))
                p = torch.softmax(logits[0], -1)
                dz = dz[0]
                quad = (p * dz * dz).sum(-1) - (p * dz).sum(-1) ** 2
                gn[n] += float(0.5 * quad.double().sum())
                del logits, dz, p, quad, tang
            ntok += b.numel()
            print(f"lote {bi + 1}/{N_EVAL}  {time.time() - t0:.0f} s", flush=True)
    gn = {n: v / ntok for n, v in gn.items()}
    OUT.write_text(json.dumps({"git": GIT, "n_tokens": ntok, "gn": gn, "seconds": time.time() - t0}, indent=1))
    print("escrito", OUT, json.dumps(gn))


if __name__ == "__main__":
    main()
