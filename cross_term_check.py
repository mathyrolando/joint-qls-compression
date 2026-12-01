#!/usr/bin/env python3
"""
Término entre capas: ¿qué aproximación de la curvatura da la escala correcta de la corrección?

Desarrollo de segundo orden de la KL con cruces entre capas (por token, etiquetas muestreadas, modelo original):
    KL ≈ 1/2 E_t[(sum_l a_{l,t})^2],   a_{l,t} = g_{l,t}^T E_l x_{l,t}.
Al comprimir la capa l en orden, las anteriores ya están fijas: A_t = sum_{k<l} a_{k,t}. El objetivo de la capa l es
    E_t[(A_t + g_t^T E x_t)^2] = cuadrático(E) + 2 tr(E^T B) + cte,   B = E_t[A_t g_t x_t^T].
Su mínimo continuo es E* = -(curvatura)^{-1} B. Se prueban tres aproximaciones del cuadrático:
    scalar  (1/m) E_t[||g||^2 ||E x||^2]          -> E* = -m B K^{-1},  K = E_t[||g||^2 x x^T]  (la de H_w)
    kfac    tr(G E H E^T), G = E[g g^T], H = E[x x^T] -> E* = -G^{-1} B H^{-1}
    rowdiag tr(diag(G) E H E^T)                     -> E*_i = -b_i H^{-1} / G_ii
Con un modelo comprimido en cascada (tube_tokw_seq, 3.0, semilla 42), para algunas capas se estima B y las
curvaturas en secuencias 0-31 y se evalúa en secuencias 64-95 (etiquetas nuevas)
    f(α) = E_t[(A_t + a_t(E_l) + α a_t(E*))^2] = c0 + 2 α c1 + α^2 c2,   α* = -c1/c2.
α* cerca de 1 = la aproximación tiene la escala correcta; α* << 1 = corrige de más. α* es diagnóstico, no un ajuste.
También se informa α* dentro de la muestra (0-31) para ver sobreajuste, y la reducción relativa de f con α = 1.

Uso (desde la raíz del repositorio):
    python -u cross_term_check.py
"""
from __future__ import annotations
import json
from pathlib import Path

import torch

from pipeline import DEV, get_opt, find_sublayers, run_compression_mode
from data_loader import get_wikitext2, set_seed
from cascade_fisher import ARM_CFGS
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "cross_term_check.json"
SEED, BUDGET, ARM = 42, 3.0, "tube_tokw_seq"
FIT, HELD = range(0, 32), range(64, 96)
TARGETS = [(3, "self_attn.v_proj"), (6, "self_attn.out_proj"), (6, "fc1"), (9, "fc2"), (11, "self_attn.k_proj"),
           (2, "fc2")]
GROUP = {"q_proj": 0, "k_proj": 0, "v_proj": 0, "out_proj": 1, "fc1": 2, "fc2": 3}
DAMP = 0.01
METHODS = ("scalar", "kfac", "rowdiag")


def order(k):
    return (k[0], GROUP[k[1].split(".")[-1]])


def damped_inv(M):
    M = M.double()
    M = M + DAMP * M.diag().mean().clamp(min=1e-30) * torch.eye(M.shape[0], dtype=M.dtype, device=M.device)
    return torch.linalg.inv(M).float()


def fisher_pass(model, lins, dataloader, idx, seed, fn):
    """Para cada secuencia: forward/backward con etiquetas muestreadas, guarda x y g de todas las capas y llama fn."""
    xs, gs = {}, {}

    def hook(key):
        def acc(g):
            gs[key] = g.reshape(-1, g.shape[-1]).detach().float()

        def f(mod, inp, out):
            xs[key] = inp[0].reshape(-1, inp[0].shape[-1]).detach().float()
            out.register_hook(acc)
        return f
    hs = [l.register_forward_hook(hook(k)) for k, l in lins.items()]
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for j in idx:
        ids = dataloader[j][0].to(DEV)
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(ids).logits.float().reshape(-1, model.config.vocab_size)
            with torch.no_grad():
                y = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).flatten()
            torch.nn.functional.cross_entropy(logits, y, reduction="sum").backward()
        with torch.no_grad():
            fn(xs, gs)
    for h in hs:
        h.remove()


def main():
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    ref = get_opt("facebook/opt-125m")
    W0 = {(i, n): l.weight.data.float().clone() for i, b in enumerate(ref.model.decoder.layers)
          for n, l in find_sublayers(b).items()}
    del ref

    cfg = dict(ARM_CFGS[ARM], bit_map=bit_map)
    cfg.pop("tokw")
    from token_weights import compute_token_weights
    cfg["token_weights"] = compute_token_weights(dataloader, 128, DEV, seed=SEED)
    set_seed(SEED)
    model = get_opt("facebook/opt-125m")
    out = run_compression_mode(model, dataloader, DEV, nsamples=128, **cfg)
    E = {(i, n): (l.weight.data.float().to(DEV) - W0[(i, n)].to(DEV)) for i, b in enumerate(model.model.decoder.layers)
         for n, l in find_sublayers(b).items()}
    print("comprimido", out["avg_effective_bits"], flush=True)
    del model
    torch.cuda.empty_cache()

    model = get_opt("facebook/opt-125m").float().to(DEV).eval()
    model.config.use_cache = False
    lins = {(i, n): l for i, b in enumerate(model.model.decoder.layers) for n, l in find_sublayers(b).items()}
    before = {t: [k for k in lins if order(k) < order(t)] for t in TARGETS}

    # 1. Estimación en FIT: B, K, G, H por capa objetivo
    st = {t: {"B": 0, "K": 0, "G": 0, "H": 0, "gg": 0.0, "n": 0} for t in TARGETS}

    def acc_fit(xs, gs):
        a = {k: (gs[k] * (xs[k] @ E[k].t())).sum(1) for k in lins}
        for t in TARGETS:
            A = sum(a[k] for k in before[t]) if before[t] else torch.zeros_like(a[t])
            x, g = xs[t], gs[t]
            s = st[t]
            s["B"] = s["B"] + (A[:, None] * g).t() @ x
            s["K"] = s["K"] + (x * g.pow(2).sum(1, keepdim=True)).t() @ x
            s["G"] = s["G"] + g.t() @ g
            s["H"] = s["H"] + x.t() @ x
            s["n"] += x.shape[0]
    fisher_pass(model, lins, dataloader, FIT, SEED + 11, acc_fit)
    corr = {}
    for t in TARGETS:
        s = st[t]
        n = s["n"]
        B, K, G, H = s["B"] / n, s["K"] / n, s["G"] / n, s["H"] / n
        m = B.shape[0]
        Hi = damped_inv(H)
        corr[t] = {"scalar": -m * B @ damped_inv(K),
                   "kfac": -damped_inv(G) @ B @ Hi,
                   "rowdiag": -(B @ Hi) / (G.diag() + DAMP * G.diag().mean()).unsqueeze(1)}
    del st
    print("correcciones estimadas", flush=True)

    # 2. Evaluación: c0, c1, c2 en FIT (dentro de la muestra) y HELD (afuera)
    def evaluate(idx, seed):
        c = {t: {"c0": 0.0, **{f"{mm}_{q}": 0.0 for mm in METHODS for q in ("c1", "c2")}, "n": 0} for t in TARGETS}

        def acc(xs, gs):
            a = {k: (gs[k] * (xs[k] @ E[k].t())).sum(1) for k in lins}
            for t in TARGETS:
                base = (sum(a[k] for k in before[t]) if before[t] else 0) + a[t]
                ct = c[t]
                ct["c0"] += float((base * base).sum())
                for mm in METHODS:
                    d = (gs[t] * (xs[t] @ corr[t][mm].t())).sum(1)
                    ct[f"{mm}_c1"] += float((base * d).sum())
                    ct[f"{mm}_c2"] += float((d * d).sum())
                ct["n"] += base.shape[0]
        fisher_pass(model, lins, dataloader, idx, seed, acc)
        res = {}
        for t in TARGETS:
            ct = c[t]
            r = {"c0": ct["c0"] / ct["n"]}
            for mm in METHODS:
                c1, c2 = ct[f"{mm}_c1"] / ct["n"], ct[f"{mm}_c2"] / ct["n"]
                r[mm] = {"alpha_opt": -c1 / max(c2, 1e-30), "rel_change_alpha1": (2 * c1 + c2) / r["c0"],
                         "rel_change_alpha_opt": -(c1 * c1 / max(c2, 1e-30)) / r["c0"]}
            res[f"{t[0]}.{t[1]}"] = r
        return res
    res_in = evaluate(FIT, SEED + 12)
    res_out = evaluate(HELD, SEED + 13)
    for key in res_out:
        print(key, "OUT", {mm: {k: round(v, 4) for k, v in res_out[key][mm].items()} for mm in METHODS},
              "IN", {mm: round(res_in[key][mm]["alpha_opt"], 4) for mm in METHODS}, flush=True)
    OUT.write_text(json.dumps({"arm": ARM, "budget": BUDGET, "seed": SEED, "damp": DAMP, "fit_seqs": list(FIT),
                               "held_seqs": list(HELD), "in_sample": res_in, "held_out": res_out, "git": GIT}, indent=2))


if __name__ == "__main__":
    main()
