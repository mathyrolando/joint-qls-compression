"""
Pesos por token para la calibración: cuánto le importa a la pérdida cada token en cada capa lineal.

w[(bloque, matriz)][j, t] = ||g_t||^2, con g_t el gradiente de la pérdida de la secuencia j respecto de la salida de
esa capa en el token t, normalizado a media 1 en cada capa. La pérdida es la entropía cruzada con etiquetas
muestreadas del propio modelo (Fisher verdadera, la curvatura de la KL); se promedian `n_draws` muestreos.
Se calcula con el modelo sin comprimir en float32 y las mismas secuencias de calibración que usa el pipeline.
collect_fisher_data junta lo que necesita el tubo con el objetivo de la Fisher por token (tube_compress(fisher=...)).

Con estos pesos, H_w = sum_t w_t x_t x_t^T reemplaza a H = sum_t x_t x_t^T: el error de cada capa pasa a pesar
los tokens según su gradiente. single_matrix_kl.py (--exact, "tokw") mide qué tan bien predice la KL.
"""
from __future__ import annotations
from typing import Dict, Tuple

import torch

from pipeline import get_opt, find_sublayers


def compute_token_weights(dataloader, nsamples: int, dev, model_id: str = "facebook/opt-125m",
                          n_draws: int = 2, seed: int = 0) -> Dict[Tuple[int, str], torch.Tensor]:
    model = get_opt(model_id).float().to(dev).eval()
    model.config.use_cache = False
    lins = {(i, n): l for i, b in enumerate(model.model.decoder.layers) for n, l in find_sublayers(b).items()}
    seqlen = model.seqlen
    w = {k: torch.zeros(nsamples, seqlen) for k in lins}
    cur = {"j": 0}

    def fwd_hook(key):
        def acc(g):
            w[key][cur["j"]] += g.reshape(-1, g.shape[-1]).float().pow(2).sum(1).cpu()

        def f(mod, inp, out):
            out.register_hook(acc)
        return f

    hs = [l.register_forward_hook(fwd_hook(k)) for k, l in lins.items()]
    gen = torch.Generator(device=dev).manual_seed(seed)
    with torch.enable_grad():
        for j, batch in enumerate(dataloader[:nsamples]):
            cur["j"] = j
            ids = batch[0].to(dev)
            for _ in range(n_draws):
                model.zero_grad(set_to_none=True)
                logits = model(ids).logits.float()
                logits = logits.reshape(-1, logits.shape[-1])
                with torch.no_grad():
                    y = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).flatten()
                torch.nn.functional.cross_entropy(logits, y, reduction="sum").backward()
    for h in hs:
        h.remove()
    del model
    torch.cuda.empty_cache()
    return {k: v / v.mean() for k, v in w.items()}


def collect_fisher_data(dataloader, dev, model_id: str = "facebook/opt-125m", n_m: int = 64, n_sample: int = 8,
                        seed: int = 0, keys=None) -> Dict[Tuple[int, str], Dict[str, torch.Tensor]]:
    """Por capa lineal, del modelo sin comprimir (float32) con etiquetas muestreadas del modelo:
      M = E_t[g_t^2 x_t^2^T]  (m x n, sobre n_m secuencias): peso por entrada de la Fisher por token;
      X, G = entradas y gradientes de salida de los tokens de las primeras n_sample secuencias (float16, CPU).
    Es lo que necesita tube_compress(fisher=...). keys restringe las capas (las etiquetas muestreadas no cambian)."""
    model = get_opt(model_id).float().to(dev).eval()
    model.config.use_cache = False
    lins = {(i, n): l for i, b in enumerate(model.model.decoder.layers) for n, l in find_sublayers(b).items()
            if keys is None or (i, n) in keys}
    M = {k: torch.zeros(l.out_features, l.in_features, device=dev) for k, l in lins.items()}
    Xs = {k: [] for k in lins}
    Gs = {k: [] for k in lins}
    xs = {}
    cur = {"j": 0}
    count = [0]

    def fwd_hook(key):
        def acc(g):
            g2 = g.reshape(-1, g.shape[-1]).float()
            x2 = xs[key]
            M[key].add_(g2.pow(2).t() @ x2.pow(2))
            if cur["j"] < n_sample:
                Xs[key].append(x2.half().cpu())
                Gs[key].append(g2.half().cpu())

        def f(mod, inp, out):
            xs[key] = inp[0].reshape(-1, inp[0].shape[-1]).detach().float()
            out.register_hook(acc)
        return f

    hs = [l.register_forward_hook(fwd_hook(k)) for k, l in lins.items()]
    gen = torch.Generator(device=dev).manual_seed(seed)
    with torch.enable_grad():
        for j, batch in enumerate(dataloader[:n_m]):
            cur["j"] = j
            ids = batch[0].to(dev)
            model.zero_grad(set_to_none=True)
            logits = model(ids).logits.float()
            logits = logits.reshape(-1, logits.shape[-1])
            with torch.no_grad():
                y = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).flatten()
            torch.nn.functional.cross_entropy(logits, y, reduction="sum").backward()
            count[0] += ids.numel()
    for h in hs:
        h.remove()
    out = {k: {"M": (M[k] / count[0]).cpu(), "X": torch.cat(Xs[k]), "G": torch.cat(Gs[k])} for k in lins}
    del model, M
    torch.cuda.empty_cache()
    return out
