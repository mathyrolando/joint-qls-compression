#!/usr/bin/env python3
"""
Diagnóstico de la cascada de v3, paso 4 (2026-11-22). Pesos de diag_save.py.

Confirmación de la causa: la Fisher por matriz con los gradientes del MODELO CUANTIZADO (el actual entero) en lugar de
los del original, sobre las 16 ventanas de la KL val. Para cada una de las 72 matrices j, con E_a = W_actual - W0,
E_h = W_hybrid - W0 y D = W_hybrid - W_actual:
  F_ctx(M) = sum_t (g_t^T M x_t)^2 / T, g con etiquetas muestreadas del modelo cuantizado, x del modelo cuantizado
           (convención "por token" del resto del código: g_t = derivada de la pérdida sumada respecto de la salida en t)
  L1_ctx(D) = sum_t gKL_t^T D x_t / T, gKL = gradiente de la KL al original (no se anula: el modelo cuantizado no está
           en el mínimo de la KL, a diferencia del original)
Predicción de segundo orden de cambiar la matriz j del actual por la de hybrid dentro del actual:
  dKL_j ≈ L1_ctx(D) + F_ctx(D) / 2   (la hessiana de Gauss-Newton de la KL en los logits es la Fisher de q)
contra lo medido en diag_swap (ctx|j − full|actual). Lo mismo en el original (L1 = 0): F_orig(E_a), F_orig(E_h), contra
iso de diag_swap.
Si la causa es la sensibilidad del modelo cuantizado: F_ctx(E_h)/F_ctx(E_a) bastante más cerca de 1 que en el original
(0.84), o L1_ctx(D) positivo y del orden de la ganancia de segundo orden.

Uso (desde la raíz del repositorio):  python diag_fisher_ctx.py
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
OUT = LAB / "results" / "diag_fisher_ctx_b3.0_s42.json"
N_EVAL, SEQ, SEED = 16, 2048, 42


def main():
    t0 = time.time()
    saved = torch.load(LAB / "checkpoints" / "diag_weights.pt", weights_only=False)
    model = get_opt("facebook/opt-125m").float().to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.decoder.layers
    lins = {}
    for i, layer in enumerate(layers):
        for name, lin in find_sublayers(layer).items():
            lins[(i, name)] = lin
    keys = list(lins)
    for k in keys:
        lins[k].weight.requires_grad_(True)  # para que las salidas tengan gradiente; los .grad se descartan
    W0 = {k: lins[k].weight.data.clone() for k in keys}
    Wa = {k: saved["actual"][k].to(DEV).float() for k in keys}
    Wh = {k: saved["hybrid"][k].to(DEV).float() for k in keys}
    M = {k: {"Ea": Wa[k] - W0[k], "Eh": Wh[k] - W0[k], "D": Wh[k] - Wa[k]} for k in keys}

    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        ref_lp = [torch.log_softmax(model(b).logits.float(), -1).half().cpu() for b in batches]

    acc = {}
    xs = {}
    mode = {"what": None, "ctx": None}

    def fwd_hook(k):
        def f(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).detach()
            xs[k] = x

            def g_hook(g):
                g = g.reshape(-1, g.shape[-1]).float()
                a = acc[mode["ctx"]][f"{k[0]}|{k[1]}"]
                x_ = xs[k]
                if mode["what"] == "fisher":
                    for nm in ("Ea", "Eh", "D"):
                        a["F_" + nm] += float((((x_ @ M[k][nm].t()) * g).sum(1).double() ** 2).sum())
                else:
                    a["L1_D"] += float(((x_ @ M[k]["D"].t()) * g).sum().double())
                    a["L1_Ea"] += float(((x_ @ M[k]["Ea"].t()) * g).sum().double())
            out.register_hook(g_hook)
        return f
    hooks = [lins[k].register_forward_hook(fwd_hook(k)) for k in keys]

    def set_weights(src):
        with torch.no_grad():
            for k in keys:
                lins[k].weight.data.copy_(src[k])

    ntok = 0
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    for ctx, src in (("orig", W0), ("actual", Wa)):
        set_weights(src)
        acc[ctx] = {f"{k[0]}|{k[1]}": {"F_Ea": 0.0, "F_Eh": 0.0, "F_D": 0.0, "L1_D": 0.0, "L1_Ea": 0.0} for k in keys}
        ntok = 0
        for bi, b in enumerate(batches):
            mode["ctx"] = ctx
            # Fisher con etiquetas muestreadas del modelo en este contexto
            mode["what"] = "fisher"
            with torch.enable_grad():
                logits = model(b).logits.float().reshape(-1, model.config.vocab_size)
                with torch.no_grad():
                    y = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).flatten()
                torch.nn.functional.cross_entropy(logits, y, reduction="sum").backward()
            # Gradiente de la KL al original (sumada sobre tokens)
            mode["what"] = "kl"
            with torch.enable_grad():
                lp = torch.log_softmax(model(b).logits.float(), -1)
                lr = ref_lp[bi].to(DEV).float()
                (lr.exp() * (lr - lp)).sum().backward()
            del logits, lp, lr
            for k in keys:
                lins[k].weight.grad = None
            xs.clear()
            ntok += b.numel()
            print(f"{ctx} lote {bi + 1}/{N_EVAL}  {time.time() - t0:.0f} s", flush=True)
    for h in hooks:
        h.remove()
    for ctx in acc:
        for v in acc[ctx].values():
            for q in v:
                v[q] /= ntok
    OUT.write_text(json.dumps({"git": GIT, "n_tokens": ntok, "per_matrix": acc, "seconds": time.time() - t0},
                              indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
