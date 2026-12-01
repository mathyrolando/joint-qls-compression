#!/usr/bin/env python3
"""
¿Por qué la calibración contra el original (shift_gamma=1) destruye el modelo (PPL 300-500 en cascade_fisher_cal)?

Separa tres causas posibles, sin el tubo, con un compresor simple (RTN 3 bits, g128) para generar el error de cascada:
  - error de código: el corrimiento W* = W + W C H^-1 tendría que bajar ||W* x̂ - W x_fp||^2 en la calibración;
  - sobreajuste: ¿baja también en secuencias de validación?
  - interacción con la cuantización: ¿cuánto crece el rango de W* y cuánto error agrega cuantizarlo?
Comprime los bloques 0..max(BLOCKS) con RTN; en los bloques de BLOCKS, para cada matriz, usa BipartiteQuantEngine
(add_batch, add_cross, apply_gradient_shift: el mismo código del pipeline) con H común, y mide en calibración (128
secuencias) y validación (16) el error de salida respecto de W x_fp para: W, W*, RTN(W), RTN(W*), con gamma 1, 0.5, 0.25.

Uso (desde la raíz del repositorio):
    python -u shift_check.py
"""
from __future__ import annotations
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

from pipeline import get_opt, find_sublayers
from engine import BipartiteQuantEngine
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "shift_check.json"
SEED, NCAL, NVAL, BLOCKS, BITS, GS = 42, 128, 16, (1, 4, 8), 3, 128
GAMMAS = (1.0, 0.5, 0.25)


def rtn(W, bits=BITS, gs=GS):
    maxq = 2 ** bits - 1
    Wg = W.float().reshape(W.shape[0], -1, gs)
    lo, hi = Wg.amin(2, keepdim=True).clamp(max=0), Wg.amax(2, keepdim=True).clamp(min=0)
    sc = ((hi - lo) / maxq).clamp(min=1e-12)
    z = torch.round(-lo / sc)
    return ((torch.clamp(torch.round(Wg / sc) + z, 0, maxq) - z) * sc).reshape(W.shape).to(W.dtype)


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=NCAL, seed=SEED, model="facebook/opt-125m")
    val = get_wikitext2_val("facebook/opt-125m").input_ids
    model = get_opt("facebook/opt-125m").to(dev).eval()
    model.config.use_cache = False
    layers = model.model.decoder.layers
    seqs = [b[0] for b in dataloader[:NCAL]] + [val[:, i * 2048:(i + 1) * 2048] for i in range(NVAL)]
    inps = torch.zeros((len(seqs), 2048, model.config.hidden_size), dtype=torch.float16, device=dev)
    cache = {"i": 0, "mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kw):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["mask"] = kw["attention_mask"]
            raise ValueError

    layers[0] = Catcher(layers[0])
    for s in seqs:
        try:
            model(s.to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    mask = cache["mask"]
    fp_inps = inps.clone()
    rows = []
    for bi in range(max(BLOCKS) + 1):
        blk = layers[bi]
        fp_blk = copy.deepcopy(blk)
        sub, fsub = find_sublayers(blk), find_sublayers(fp_blk)
        if bi in BLOCKS:
            engs = {n: BipartiteQuantEngine(sub[n]) for n in sub}
            X, XF = {n: [] for n in sub}, {n: [] for n in sub}
            xfp = {}
            hs = [fsub[n].register_forward_hook((lambda n: lambda m, i, o: xfp.__setitem__(n, i[0].data))(n)) for n in fsub]

            def hook(n):
                def f(m, i, o):
                    x = i[0].data
                    if cur["j"] < NCAL:
                        engs[n].add_batch(x, o.data)
                        engs[n].add_cross(x, xfp[n])
                    X[n].append(x.reshape(-1, x.shape[-1]).cpu())
                    XF[n].append(xfp[n].reshape(-1, x.shape[-1]).cpu())
                return f
            hs += [sub[n].register_forward_hook(hook(n)) for n in sub]
            cur = {"j": 0}
            for j in range(len(seqs)):
                cur["j"] = j
                fp_blk(fp_inps[j].unsqueeze(0), attention_mask=mask)
                blk(inps[j].unsqueeze(0), attention_mask=mask)
            for h in hs:
                h.remove()
            for n, eng in engs.items():
                W = sub[n].weight.data.float().clone()
                Xc, XFc = torch.cat(X[n][:NCAL]), torch.cat(XF[n][:NCAL])
                Xv, XFv = torch.cat(X[n][NCAL:]), torch.cat(XF[n][NCAL:])

                def err(Wa, Xs, XFs, chunk=32768):
                    tot, base = 0.0, 0.0
                    for s in range(0, Xs.shape[0], chunk):
                        x, xf = Xs[s:s + chunk].to(dev).float(), XFs[s:s + chunk].to(dev).float()
                        tgt = xf @ W.t()
                        tot += float((x @ Wa.t() - tgt).pow(2).sum())
                        base += float(tgt.pow(2).sum())
                    return tot / base
                rec = {"block": bi, "matrix": n,
                       "input_rel_err_cal": float((XFc - Xc).float().pow(2).sum() / XFc.float().pow(2).sum()),
                       "cal": {"W": err(W, Xc, XFc), "rtn_W": err(rtn(W), Xc, XFc)},
                       "val": {"W": err(W, Xv, XFv), "rtn_W": err(rtn(W), Xv, XFv)}}
                W_eng0 = eng.W_orig.clone()
                for g in GAMMAS:
                    eng.W_orig = W_eng0.clone()
                    eng.apply_gradient_shift(g)
                    Ws = eng.W_orig.float()
                    rec["cal"][f"shift{g}"] = err(Ws, Xc, XFc)
                    rec["val"][f"shift{g}"] = err(Ws, Xv, XFv)
                    rec["cal"][f"rtn_shift{g}"] = err(rtn(Ws), Xc, XFc)
                    rec["val"][f"rtn_shift{g}"] = err(rtn(Ws), Xv, XFv)
                    rec[f"dW_rel{g}"] = float((Ws - W).norm() / W.norm())
                    rec[f"range_ratio{g}"] = float(((Ws.reshape(W.shape[0], -1, GS).amax(2) - Ws.reshape(W.shape[0], -1, GS).amin(2))
                                                    / (W.reshape(W.shape[0], -1, GS).amax(2) - W.reshape(W.shape[0], -1, GS).amin(2))).mean())
                eng.W_orig = W_eng0
                rows.append(rec)
                print(json.dumps(rec), flush=True)
            del engs, X, XF
        # avanzar: flujo comprimido con RTN, flujo original sin tocar
        for j in range(len(seqs)):
            fp_inps[j] = fp_blk(fp_inps[j].unsqueeze(0), attention_mask=mask)[0]
        for n in sub:
            sub[n].weight.data = rtn(sub[n].weight.data)
        for j in range(len(seqs)):
            inps[j] = blk(inps[j].unsqueeze(0), attention_mask=mask)[0]
        del fp_blk
        OUT.write_text(json.dumps({"bits": BITS, "groupsize": GS, "gammas": GAMMAS, "rows": rows, "git": GIT}, indent=2))


if __name__ == "__main__":
    main()
