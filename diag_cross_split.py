#!/usr/bin/env python3
"""
¿Dónde están los cruces? (2026-11-22). Pesos de diag_save.py.

Recalcula la matriz G de 144 x 144 de diag_select.py (mismas 16 secuencias de calibración, mismas etiquetas
muestreadas, misma semilla) y la guarda. Con G, el daño de segundo orden de una combinación c es
GN(c) = 1/2 sum_{i,j} G[c_i, c_j], y se parte por la distancia entre bloques d = |bloque_i - bloque_j|:
  propio (i = j), cruces dentro del bloque (d = 0, i != j), cruces entre bloques a distancia d = 1, ..., 11.
Para actual, hybrid y la selección de diag_select. Lo que se mira es cuánto del aumento de cruces de hybrid sobre
actual cae dentro del bloque (lo único que un ajuste por bloque, como el TM de 3BASiL, puede ver).
Control: GN de actual, hybrid y selección igual al de diag_select dentro de 0.5%.

Uso (desde la raíz del repositorio):  python diag_cross_split.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch
from torch.func import functional_call, jvp

from pipeline import DEV, find_sublayers, get_opt
from data_loader import get_wikitext2, set_seed
from provenance import GIT

LAB = Path(__file__).resolve().parent
OUT = LAB / "results" / "diag_cross_split_b3.0_s42.json"
SEL = LAB / "results" / "diag_select_b3.0_s42.json"
SEED, N_CAL, SEQ, K = 42, 16, 2048, 8
ARMS = ("actual", "hybrid")


def split(G, keys, c):
    idx = [2 * i + c[i] for i in range(len(keys))]
    blk = [k[0] for k in keys]
    own, by_d = 0.0, {}
    for a, i in enumerate(idx):
        for b, j in enumerate(idx):
            v = 0.5 * float(G[i, j])
            if a == b:
                own += v
            else:
                d = abs(blk[a] - blk[b])
                by_d[d] = by_d.get(d, 0.0) + v
    return {"total": own + sum(by_d.values()), "own": own, "cross_d0": by_d.get(0, 0.0),
            "cross_d1": by_d.get(1, 0.0), "cross_d2plus": sum(v for d, v in by_d.items() if d >= 2),
            "cross_by_d": {str(d): by_d[d] for d in sorted(by_d)}}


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
    nk = len(keys)

    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    cal = [b[0].to(DEV) for b in dataloader[:N_CAL]]
    gen = torch.Generator(device=DEV).manual_seed(SEED + 7)
    S = torch.zeros(2 * nk, N_CAL * SEQ * K)
    zero = {pn: torch.zeros_like(p) for pn, p in params.items()}
    with torch.no_grad():
        for bi, b in enumerate(cal):
            logits = model(b).logits.float()[0]
            p = torch.softmax(logits, -1)
            y = torch.multinomial(p, K, replacement=True, generator=gen)
            del logits
            for i, k in enumerate(keys):
                for a, arm in enumerate(ARMS):
                    tang = dict(zero)
                    tang[pname[k]] = saved[arm][k].to(DEV).float() - params[pname[k]]
                    _, dz = jvp(lambda ps: functional_call(model, ps, (b,)).logits.float(), (params,), (tang,))
                    dz = dz[0]
                    s = dz.gather(1, y) - (p * dz).sum(1, keepdim=True)
                    S[2 * i + a, bi * SEQ * K:(bi + 1) * SEQ * K] = s.reshape(-1).cpu()
                    del dz, s
            del p
            print(f"calibración {bi + 1}/{N_CAL}  {time.time() - t0:.0f} s", flush=True)
    G = (S.double() @ S.double().T) / S.shape[1]
    del S

    picked = set(json.loads(SEL.read_text())["select_hybrid_keys"])
    choices = {"actual": [0] * nk, "hybrid": [1] * nk,
               "select": [int(f"{k[0]}|{k[1]}" in picked) for k in keys]}
    parts = {n: split(G, keys, c) for n, c in choices.items()}
    diff = {f: parts["hybrid"][f] - parts["actual"][f]
            for f in ("total", "own", "cross_d0", "cross_d1", "cross_d2plus")}
    ref = json.loads(SEL.read_text())["gn_cal"]
    control = {n: parts[n]["total"] / ref[n] - 1 for n in choices}
    OUT.write_text(json.dumps({
        "git": GIT, "n_cal": N_CAL, "samples_per_token": K, "keys": [f"{k[0]}|{k[1]}" for k in keys],
        "parts": parts, "hybrid_minus_actual": diff, "control_vs_diag_select": control,
        "G": G.tolist(), "seconds": time.time() - t0}))
    print("partes", json.dumps(parts, indent=1))
    print("hybrid - actual", json.dumps(diff), "control", json.dumps(control))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
