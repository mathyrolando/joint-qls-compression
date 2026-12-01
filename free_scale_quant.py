#!/usr/bin/env python3
"""
ADMM-Q con escala libre: cuantizador de Q para un target W - L - S dado (2026-11-21).

Es joint_q_free_scale.py sin el arranque ingenuo: arranca de la Q y la grilla que dio ADMM-H sobre el mismo target
(en el pipeline, la del tubo) y no toca L ni S. Por grupo, la proyección del ADMM alterna redondeo y mínimos
cuadrados de escala y cero (pesados por d_j^2, cero continuo); cada 25 iteraciones el candidato reajusta escala y cero
en la vara completa con los niveles fijos; se guarda el mejor por f, empezando por el de ADMM-H, así que por matriz
nunca empeora en su vara. Antecedentes: Leng et al. 2018 (escala dentro de la proyección del ADMM), SchurQuant
(alternar niveles y reajuste cerrado de escala y cero en PTQ de LLM).
"""
from __future__ import annotations
from typing import Any, Dict

import torch

from joint_admm import Metric
from joint_qs_v3 import project_free, refit_scales_f


def free_scale_quant(eng, W: torch.Tensor, Rfix: torch.Tensor, Q0: torch.Tensor, s0: torch.Tensor, z0: torch.Tensor,
                     wbits: int, groupsize: int, iters: int = 300, eval_every: int = 25, inner: int = 3,
                     percdamp: float = 0.01) -> Dict[str, Any]:
    """Rfix = L + S (fijas). Cuantiza T = W - Rfix. Q0, s0, z0: salida de ADMM-H sobre T (s0, z0 de m x n)."""
    maxq = 2 ** wbits - 1
    met = Metric(None, eng.H.float(), W.device, percdamp, col_scale=True)
    d = met.d
    rho0, gamma, rho_every = 0.1, 1.1, 3
    if met.cond > 5e4:
        rho0, gamma = (0.01 if met.cond > 3e5 else 0.05), 1.05
    Tu = W - Rfix

    def f_of(Qu):
        return met.f((Qu - Tu) * d)

    f0 = f_of(Q0)
    best = {"f": f0, "Q": Q0.clone(), "stage": "admm_h", "it": -1}

    def consider(Qu, it, stage):
        fv = f_of(Qu)
        if fv < best["f"]:
            best.update(f=fv, Q=Qu.clone(), it=it, stage=stage)

    sg, zg = s0[:, ::groupsize].clone(), z0[:, ::groupsize].clone()
    T = Tu * d
    Qc = T.clone()
    DQ, K, sg, zg = project_free(Qc, d, sg, zg, maxq, groupsize, inner)
    VQ = torch.zeros_like(W)
    rho = rho0
    for it in range(iters):
        Qc = met.sylvester(met.apply(T) + rho * DQ - VQ, rho)
        DQ, K, sg, zg = project_free(Qc + VQ / rho, d, sg, zg, maxq, groupsize, inner)
        VQ = VQ + rho * (Qc - DQ)
        if (it + 1) % eval_every == 0 or it == iters - 1:
            consider(DQ / d, it, "joint")
            ref = refit_scales_f(met, d, K, Tu, groupsize)
            if ref is not None:
                consider(ref[2], it, "joint_refit")
        if (it + 1) % rho_every == 0:
            rho *= gamma
    return {"Q": best["Q"], "f_init": f0, "f_best": best["f"], "best_stage": best["stage"], "best_it": best["it"]}
