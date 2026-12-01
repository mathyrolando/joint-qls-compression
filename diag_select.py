#!/usr/bin/env python3
"""
¿Cuánto rinde elegir las matrices mirando los cruces? (2026-11-22). Pesos de
diag_save.py (actual y hybrid = v3 sobre las entradas del actual).

1. Para cada una de las 144 versiones (72 matrices x {actual, hybrid}), con 16 secuencias de CALIBRACIÓN, la derivada
   direccional de los logits del original, dz_t = J_t E (jvp), y su proyección sobre K etiquetas muestreadas del
   original: s_{t,k} = (e_{y_k} - p_t)^T dz_t. Como E_y[(e_y - p)(e_y - p)^T] = diag(p) - p p^T (la hessiana de la
   KL en el original), el daño de segundo orden de una combinación c es GN(c) = 1/2 * mean_{t,k} (sum_i s_{c_i})^2,
   con los cruces entre matrices incluidos. Se guarda la matriz G = S S^T / (T K) de 144 x 144.
2. Selección con cruces: búsqueda local (un cambio por vez, el que más baja GN) desde todo actual y desde todo hybrid;
   la mejor. Control sin cruces: por matriz, la versión de menor término propio G[c, c].
3. KL val (16 ventanas, como cascade_v3 / diag_swap) de actual, hybrid, selección con cruces y control.

Uso (desde la raíz del repositorio):  python diag_select.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch
from torch.func import functional_call, jvp

from pipeline import DEV, find_sublayers, get_opt
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from provenance import GIT

LAB = Path(__file__).resolve().parent
OUT = LAB / "results" / "diag_select_b3.0_s42.json"
SEED, N_CAL, N_EVAL, SEQ, K = 42, 16, 16, 2048, 8
ARMS = ("actual", "hybrid")


def gn_of(G, idx):
    i = torch.tensor(idx)
    return 0.5 * float(G[i][:, i].sum())


def local_search(G, nkeys, start):
    c = list(start)
    cur = gn_of(G, [2 * i + c[i] for i in range(nkeys)])
    while True:
        best, best_v = None, cur
        for i in range(nkeys):
            c2 = c.copy()
            c2[i] = 1 - c2[i]
            v = gn_of(G, [2 * j + c2[j] for j in range(nkeys)])
            if v < best_v - 1e-12:
                best, best_v = i, v
        if best is None:
            return c, cur
        c[best] = 1 - c[best]
        cur = best_v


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
    S = torch.zeros(2 * nk, N_CAL * SEQ * K)  # fila 2i: actual de la matriz i; 2i+1: hybrid
    zero = {pn: torch.zeros_like(p) for pn, p in params.items()}
    with torch.no_grad():
        for bi, b in enumerate(cal):
            logits = model(b).logits.float()[0]
            p = torch.softmax(logits, -1)
            y = torch.multinomial(p, K, replacement=True, generator=gen)  # (T, K)
            del logits
            for i, k in enumerate(keys):
                for a, arm in enumerate(ARMS):
                    tang = dict(zero)
                    tang[pname[k]] = saved[arm][k].to(DEV).float() - params[pname[k]]
                    _, dz = jvp(lambda ps: functional_call(model, ps, (b,)).logits.float(), (params,), (tang,))
                    dz = dz[0]
                    s = dz.gather(1, y) - (p * dz).sum(1, keepdim=True)  # (T, K)
                    S[2 * i + a, bi * SEQ * K:(bi + 1) * SEQ * K] = s.reshape(-1).cpu()
                    del dz, s
            del p
            print(f"calibración {bi + 1}/{N_CAL}  {time.time() - t0:.0f} s", flush=True)
    G = (S.double() @ S.double().T) / S.shape[1]
    del S

    all_a, all_h = [0] * nk, [1] * nk
    sel_a, v_a = local_search(G, nk, all_a)
    sel_h, v_h = local_search(G, nk, all_h)
    sel, v_sel = (sel_a, v_a) if v_a <= v_h else (sel_h, v_h)
    ctrl = [int(G[2 * i + 1, 2 * i + 1] < G[2 * i, 2 * i]) for i in range(nk)]
    choices = {"actual": all_a, "hybrid": all_h, "select": sel, "control": ctrl}
    gn_cal = {n: gn_of(G, [2 * i + c[i] for i in range(nk)]) for n, c in choices.items()}
    print("GN calibración", gn_cal, "búsqueda desde actual", v_a, "desde hybrid", v_h, flush=True)

    # KL val con el modelo en fp16, como diag_swap
    del model, params, zero
    torch.cuda.empty_cache()
    model = get_opt("facebook/opt-125m").to(DEV).eval()
    lins = {}
    for i, layer in enumerate(model.model.decoder.layers):
        for name, lin in find_sublayers(layer).items():
            lins[(i, name)] = lin
    W0 = {k: lins[k].weight.data.clone() for k in keys}
    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    kl = {}
    with torch.no_grad():
        for k in keys:
            lins[k].weight.data.copy_(W0[k])
        ref = [torch.log_softmax(model(b).logits.float(), -1).half().cpu() for b in batches]
        ntok = sum(b.numel() for b in batches)
        for n, c in choices.items():
            for i, k in enumerate(keys):
                lins[k].weight.data.copy_(saved[ARMS[c[i]]][k].to(DEV))
            tot = 0.0
            for b, lr in zip(batches, ref):
                lr = lr.to(DEV).float()
                lp = torch.log_softmax(model(b).logits.float(), -1)
                tot += float((lr.exp() * (lr - lp)).sum())
            kl[n] = tot / ntok
            print("KL val", n, kl[n], flush=True)

    wbits = saved["wbits"]
    picked = [f"{k[0]}|{k[1]}" for i, k in enumerate(keys) if sel[i] == 1]
    by_bits = {}
    for i, k in enumerate(keys):
        d = by_bits.setdefault(str(wbits[k]), {"n": 0, "hybrid": 0})
        d["n"] += 1
        d["hybrid"] += sel[i]
    OUT.write_text(json.dumps({
        "git": GIT, "n_cal": N_CAL, "samples_per_token": K, "gn_cal": gn_cal, "kl_val": kl,
        "kl_val_vs_actual": {n: kl[n] / kl["actual"] - 1 for n in kl},
        "search": {"from_actual": v_a, "from_hybrid": v_h},
        "n_hybrid": {n: sum(c) for n, c in choices.items()}, "select_hybrid_by_bits": by_bits,
        "select_hybrid_keys": picked, "seconds": time.time() - t0}, indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
