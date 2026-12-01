#!/usr/bin/env python3
"""
Diagnóstico de la cascada de v3, paso 3 (2026-11-22). Pesos de diag_save.py.

diag_swap mostró que la matriz de v3 (hybrid) rinde sola sobre el original y deja de rendir dentro del actual ya
cuantizado, sobre todo en los bloques 0 a 5. Acá se separa con quién interactúa, bloque por bloque y para actual y
hybrid en el bloque l:
  up    bloques < l del actual, bloque l del brazo, resto original (interacción con el error que entra)
  down  bloque l del brazo, bloques > l del actual, resto original (interacción con las capas cuantizadas de después)
  both  todo actual salvo el bloque l (lo que midió ctx por bloque)
Además, por matriz y brazo (actual, v3, hybrid), el peso de la media en el error de salida (medición 8 del 11-12):
  s = ||E mu||^2 / E||E x||^2 con x las entradas de la matriz en el ORIGINAL sobre las 16 ventanas (mu = media de x).
Error sistemático (s grande) se suma en amplitud entre capas; el de media cero, en cuadratura (D3).

Uso (desde la raíz del repositorio):  python diag_ctx.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch

from pipeline import DEV, find_sublayers, get_opt
from test_shift import get_wikitext2_val
from provenance import GIT

LAB = Path(__file__).resolve().parent
OUT = LAB / "results" / "diag_ctx_b3.0_s42.json"
N_EVAL, SEQ = 16, 2048


def main():
    t0 = time.time()
    saved = torch.load(LAB / "checkpoints" / "diag_weights.pt", weights_only=False)
    model = get_opt("facebook/opt-125m").to(DEV).eval()
    layers = model.model.decoder.layers
    nblk = len(layers)
    lins = {}
    for i, layer in enumerate(layers):
        for name, lin in find_sublayers(layer).items():
            lins[(i, name)] = lin
    keys = list(lins)
    src = {"orig": {k: lins[k].weight.data.clone() for k in keys}}
    for a in ("actual", "v3", "hybrid"):
        src[a] = {k: saved[a][k].to(DEV) for k in keys}
    cur = {k: "orig" for k in keys}

    def setcfg(cfg):
        for k in keys:
            lab = cfg.get(k, "orig")
            if cur[k] != lab:
                lins[k].weight.data.copy_(src[lab][k])
                cur[k] = lab

    cfgs = {}
    for l in range(nblk):
        for a in ("actual", "hybrid"):
            mine = {k: a for k in keys if k[0] == l}
            cfgs[f"up|{a}|{l}"] = {**{k: "actual" for k in keys if k[0] < l}, **mine}
            cfgs[f"down|{a}|{l}"] = {**{k: "actual" for k in keys if k[0] > l}, **mine}
            cfgs[f"both|{a}|{l}"] = {**{k: "actual" for k in keys if k[0] != l}, **mine}

    # Momentos de las entradas de cada matriz en el original
    mom = {k: {"n": 0, "sum": None, "xx": None} for k in keys}

    def mk_hook(k):
        def h(m, inp, out):
            if not collect[0]:
                return
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            d = mom[k]
            d["n"] += x.shape[0]
            d["sum"] = x.sum(0) if d["sum"] is None else d["sum"] + x.sum(0)
            d["xx"] = x.T @ x if d["xx"] is None else d["xx"] + x.T @ x
        return h
    collect = [False]
    hooks = [lins[k].register_forward_hook(mk_hook(k)) for k in keys]

    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    ntok = sum(b.numel() for b in batches)
    kl = {n: 0.0 for n in cfgs}
    with torch.no_grad():
        for bi, b in enumerate(batches):
            setcfg({})
            collect[0] = True
            lr = torch.log_softmax(model(b).logits.float(), -1)
            collect[0] = False
            for n, cfg in cfgs.items():
                setcfg(cfg)
                lp = torch.log_softmax(model(b).logits.float(), -1)
                kl[n] += float((lr.exp() * (lr - lp)).sum())
                del lp
            print(f"lote {bi + 1}/{N_EVAL}  {time.time() - t0:.0f} s", flush=True)
    for h in hooks:
        h.remove()
    kl = {n: v / ntok for n, v in kl.items()}

    bias = {}
    for k in keys:
        d = mom[k]
        mu = d["sum"] / d["n"]
        Hm = d["xx"] / d["n"]
        W0 = src["orig"][k].float()
        bias[f"{k[0]}|{k[1]}"] = {}
        for a in ("actual", "v3", "hybrid"):
            E = src[a][k].float() - W0
            m2 = float(((E @ mu) ** 2).sum())
            tot = float(((E @ Hm) * E).sum())
            bias[f"{k[0]}|{k[1]}"][a] = {"mean2": m2, "tot": tot, "s": m2 / tot}
    OUT.write_text(json.dumps({"git": GIT, "n_tokens": ntok, "kl": kl, "bias": bias, "seconds": time.time() - t0},
                              indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
