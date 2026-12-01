#!/usr/bin/env python3
"""
¿Le duele más al modelo un error de pesos que encoge la salida que uno de ruido del mismo tamaño?

Para un conjunto de capas lineales (un tipo de matriz en los 12 bloques, o todas), se perturban los pesos de
dos maneras con el mismo tamaño de error en la métrica de H (error de salida medio ||E x||^2 igual):
  encogimiento  W' = (1 - gamma) W                  -> ||E x||^2 = gamma^2 E||W x||^2
  ruido         W' = W + E, E gaussiana iid          -> sigma^2 = gamma^2 E||W x||^2 / (m E||x||^2)
y se mide la KL(p_original || p_perturbado) media por token en WikiText-2 validación.
El cociente KL_encogimiento / KL_ruido estima cuánto más pesa el encogimiento (1 + kappa).

Modelo sin comprimir en float32. E||x||^2 y E||W x||^2 de cada capa salen de la calibración estándar
(WikiText-2 train, semilla 42). El ruido se promedia sobre varias semillas.

Uso (desde la raíz del repositorio):
    python shrink_vs_noise.py
"""
from __future__ import annotations
import json
from pathlib import Path

import torch

from pipeline import get_opt, find_sublayers
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from provenance import GIT

OUT = Path(__file__).resolve().parent / "results" / "shrink_vs_noise.json"
SEED, N_CALIB, N_EVAL = 42, 32, 24
GAMMAS = (0.02, 0.05, 0.1)
NOISE_SEEDS = (0, 1, 2)
TYPES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2", "all")


@torch.no_grad()
def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEED)
    model = get_opt("facebook/opt-125m").float().to(dev).eval()
    model.config.use_cache = False
    seqlen = model.seqlen
    lins = {}
    for i, blk in enumerate(model.model.decoder.layers):
        for name, lin in find_sublayers(blk).items():
            lins[(i, name)] = lin

    # E||x||^2 y E||W x||^2 por capa (sin sesgo), sobre la calibración estándar
    calib, _ = get_wikitext2(nsamples=N_CALIB, seed=SEED, model="facebook/opt-125m")
    acc = {k: [0.0, 0.0, 0] for k in lins}

    def hook(key):
        def f(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            a = acc[key]
            a[0] += float((x * x).sum())
            a[1] += float(((x @ mod.weight.t()) ** 2).sum())
            a[2] += x.shape[0]
        return f

    hs = [lin.register_forward_hook(hook(k)) for k, lin in lins.items()]
    for batch in calib:
        model(batch[0].to(dev))
    for h in hs:
        h.remove()
    stats = {k: (a[0] / a[2], a[1] / a[2]) for k, a in acc.items()}  # (E||x||^2, E||Wx||^2) por token

    val = get_wikitext2_val("facebook/opt-125m").input_ids
    batches = [val[:, i * seqlen:(i + 1) * seqlen].to(dev) for i in range(N_EVAL)]

    def kl() -> float:
        tot, cnt = 0.0, 0
        for b in batches:
            lr = torch.log_softmax(ref(b), -1)
            lp = torch.log_softmax(model(b).logits.float(), -1)
            tot += float((lr.exp() * (lr - lp)).sum())
            cnt += b.numel()
        return tot / cnt

    ref_model = get_opt("facebook/opt-125m").float().to(dev).eval()
    ref = lambda b: ref_model(b).logits.float()

    def perturb(keys, mode, gamma, seed=0):
        orig = {k: lins[k].weight.data.clone() for k in keys}
        gen = torch.Generator(device=dev).manual_seed(seed)
        for k in keys:
            W = lins[k].weight.data
            if mode == "shrink":
                W.mul_(1 - gamma)
            else:
                m = W.shape[0]
                ex2, eWx2 = stats[k]
                sigma = gamma * (eWx2 / (m * ex2)) ** 0.5
                W.add_(sigma * torch.randn(W.shape, generator=gen, device=dev))
        return orig

    def restore(orig):
        for k, w in orig.items():
            lins[k].weight.data.copy_(w)

    rows = []
    for t in TYPES:
        keys = list(lins) if t == "all" else [k for k in lins if k[1] == t]
        for g in GAMMAS:
            o = perturb(keys, "shrink", g)
            k_shrink = kl()
            restore(o)
            k_noise = []
            for s in NOISE_SEEDS:
                o = perturb(keys, "noise", g, seed=s)
                k_noise.append(kl())
                restore(o)
            kn = sum(k_noise) / len(k_noise)
            rec = {"type": t, "gamma": g, "kl_shrink": k_shrink, "kl_noise_mean": kn, "kl_noise_seeds": k_noise,
                   "ratio_shrink_over_noise": k_shrink / max(kn, 1e-30)}
            rows.append(rec)
            print(f"{t:18s} gamma {g:.2f}: KL encogimiento {k_shrink:.5f}  ruido {kn:.5f} "
                  f"(semillas {', '.join(f'{v:.5f}' for v in k_noise)})  cociente {rec['ratio_shrink_over_noise']:.2f}",
                  flush=True)
    OUT.write_text(json.dumps({"model": "facebook/opt-125m", "dtype": "float32", "n_calib": N_CALIB,
                               "n_eval_seqs": N_EVAL, "eval": "WikiText-2 validación", "rows": rows,
                               "git": GIT}, indent=2))


if __name__ == "__main__":
    main()
