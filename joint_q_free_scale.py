#!/usr/bin/env python3
"""
Control de v3 con S fija (2026-11-21).
Mismo algoritmo que joint_qs_v3 (proyección de Q con la escala y el cero dentro, candidato con reajuste de (s, z) en
la vara, ADMM-H final como red de seguridad), pero S queda en el arranque ingenuo: no hay paso de S ni top-k.
Es un cuantizador de Q para el target W - S fijo. Si rinde como v3, la ganancia de v3 es de cuantizar mejor Q y no
de mover Q y S juntas.
"""
from __future__ import annotations
from typing import Any, Dict

import torch

from joint_admm import Metric
from joint_qs_free import admm_h_on, naive_S
from joint_qs_v3 import project_free, refit_scales_f


def joint_q_free_scale(eng, W: torch.Tensor, k: int, wbits: int, groupsize: int, s_val_bits: int = 4,
                       alpha_min: float = 0.70, iters: int = 300, eval_every: int = 25, inner: int = 3,
                       percdamp: float = 0.01, S_init: torch.Tensor | None = None) -> Dict[str, Any]:
    maxq = 2 ** wbits - 1
    met = Metric(None, eng.H.float(), W.device, percdamp, col_scale=True)
    d = met.d
    rho0, gamma, rho_every = 0.1, 1.1, 3
    if met.cond > 5e4:
        rho0, gamma = (0.01 if met.cond > 3e5 else 0.05), 1.05

    def f_of(Qu, Su):
        return met.f((Qu + Su - W) * d)

    # S_init (11-30): S dada desde afuera (la del tubo) en lugar de la elegida por magnitud ponderada.
    S0 = naive_S(eng, W, d, k, s_val_bits) if S_init is None else S_init.to(W.dtype)
    Q0, s0, z0 = admm_h_on(eng, W - S0, wbits, groupsize, alpha_min)
    sg, zg = s0[:, ::groupsize].clone(), z0[:, ::groupsize].clone()
    f_naive = f_of(Q0, S0)
    best = {"f": f_naive, "Q": Q0.clone(), "stage": "naive", "it": -1}
    history = [{"it": -1, "stage": "naive", "f": f_naive}]

    def consider(Qu, it, stage):
        fv = f_of(Qu, S0)
        history.append({"it": it, "stage": stage, "f": fv})
        if fv < best["f"]:
            best.update(f=fv, Q=Qu.clone(), it=it, stage=stage)
        return fv

    T = (W - S0) * d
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
            ref = refit_scales_f(met, d, K, W - S0, groupsize)
            if ref is not None:
                consider(ref[2], it, "joint_refit")
        if (it + 1) % rho_every == 0:
            rho *= gamma
    phase_f = min(h["f"] for h in history if h["stage"] in ("joint", "joint_refit"))
    return {"Q": best["Q"], "S": S0, "f_naive": f_naive, "f_phase": phase_f, "f_best": best["f"],
            "best_stage": best["stage"], "history": history}
