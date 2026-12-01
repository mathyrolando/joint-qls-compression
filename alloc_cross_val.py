#!/usr/bin/env python3
"""
¿Los cruces del reparto estaban sobreajustados a la muestra? (2026-11-23).

Con las versiones de alloc_cross_save.py, solo las que usan los cinco brazos de alloc_cross_b3.0_s42.json, recalcula
G (mismo segundo orden: jvp desde el bloque de cada matriz, K = 8 etiquetas muestreadas del original por token) sobre
dos muestras que la búsqueda no vio:
  cal2: secuencias de calibración 8 a 15 (alloc_cross usó 0 a 7),
  val:  las 16 ventanas de validación de la KL val.
Para cada brazo: daño previsto total, término propio y cruces, en cada muestra.

Uso (desde la raíz del repositorio):  python alloc_cross_val.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch
from torch.func import jvp

from pipeline import DEV, find_sublayers, get_opt
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from provenance import GIT
from alloc_cross import run_tail, VERS, SEED, SEQ, K

LAB = Path(__file__).resolve().parent
RES = LAB / "results" / "alloc_cross_b3.0_s42.json"
OUT = LAB / "results" / "alloc_cross_val_b3.0_s42.json"


def gmat(model, layers, lin_of, flat, seqs, gen):
    S = torch.zeros(len(flat), len(seqs) * SEQ * K)
    with torch.no_grad():
        for bi, b in enumerate(seqs):
            kws, hs = {}, {}

            def grab(li):
                def pre(mod, args, kwargs):
                    kw = {kk: (vv.detach() if torch.is_tensor(vv) else vv) for kk, vv in kwargs.items()}
                    if args:
                        hs[li] = args[0].detach()
                    else:
                        hs[li] = kw.pop("hidden_states")
                        args = (None,)
                    kws[li] = (tuple(a.detach() if torch.is_tensor(a) else a for a in args), kw)
                return pre

            hd = [layers[li].register_forward_pre_hook(grab(li), with_kwargs=True) for li in range(len(layers))]
            logits = model(b, use_cache=False).logits.float()[0]
            for h_ in hd:
                h_.remove()
            pr = torch.softmax(logits, -1)
            y = torch.multinomial(pr, K, replacement=True, generator=gen)
            del logits
            for vi, (k, W) in enumerate(flat):
                li, name, lin = lin_of[k]
                W0 = lin.weight.detach()
                E = W.to(DEV).float() - W0
                _, dz = jvp(lambda Wt: run_tail(model, li, hs[li], kws, (name, Wt)).float(), (W0,), (E,))
                dz = dz[0]
                s = dz.gather(1, y) - (pr * dz).sum(1, keepdim=True)
                S[vi, bi * SEQ * K:(bi + 1) * SEQ * K] = s.reshape(-1).cpu()
                del dz, s, E
            del pr, hs, kws
            print(f"  secuencia {bi + 1}/{len(seqs)}", flush=True)
    return (S.double() @ S.double().T) / S.shape[1]


def main():
    t0 = time.time()
    res = json.loads(RES.read_text())
    choices = res["choices"]
    vers = torch.load(VERS, weights_only=False)["versions"]
    used = sorted({(k, tuple(v)) for c in choices.values() for k, v in c.items()})
    idx = {u: i for i, u in enumerate(used)}
    flat = []
    for k, tg in used:
        tg_ = (int(tg[0]), int(tg[1]), float(tg[2]), int(tg[3]))
        flat.append((k, vers[k]["opts"][tg_]["W"]))
    del vers
    print("versiones usadas:", len(flat), flush=True)

    model = get_opt("facebook/opt-125m").float().to(DEV).eval()
    model.config.use_cache = False
    layers = model.model.decoder.layers
    lin_of = {f"{i}.{n}": (i, n, l) for i, layer in enumerate(layers) for n, l in find_sublayers(layer).items()}

    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    samples = {"cal2": [b[0].to(DEV) for b in dataloader[8:16]]}
    valenc = get_wikitext2_val("facebook/opt-125m")
    samples["val"] = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(16)]

    out = {}
    for sn, seqs in samples.items():
        print("muestra", sn, flush=True)
        G = gmat(model, layers, lin_of, flat, seqs, torch.Generator(device=DEV).manual_seed(SEED + 11))
        out[sn] = {}
        for n, c in choices.items():
            ii = torch.tensor([idx[(k, tuple(v))] for k, v in c.items()])
            tot = 0.5 * float(G[ii][:, ii].sum())
            own = 0.5 * float(G[ii, ii].sum())
            out[sn][n] = {"gn": tot, "own": own, "cross": tot - own}
        for n in choices:
            out[sn][n]["vs_propio_ls"] = out[sn][n]["gn"] / out[sn]["propio_ls"]["gn"] - 1
        print(sn, json.dumps(out[sn], indent=1), f"{time.time() - t0:.0f} s", flush=True)
    kl = {n: res["summary"][n]["kl_val"] for n in choices}
    gn_cal = {n: res["summary"][n]["gn_cal"] for n in choices}
    OUT.write_text(json.dumps({"git": GIT, "n_versions": len(flat), "samples": {"cal2": "dataloader[8:16]",
                               "val": "16 ventanas de la KL val"}, "samples_per_token": K, "gn": out,
                               "gn_cal_alloc_cross": gn_cal, "kl_val": kl, "seconds": time.time() - t0}, indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
