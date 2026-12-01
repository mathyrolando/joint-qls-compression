#!/usr/bin/env python3
"""
Q pura con el cuantizador de v3 (2026-11-28).
Es el mismo cuantizador que compare_bits.q_free_scale (ADMM-Q con la escala y el cero de cada grupo dentro de la
proyección, reajuste en la vara, arranque y red de seguridad ADMM-H, misma regla de ρ) con S = 0, pero además
devuelve la Q del mejor candidato, para poder usarlo en cascada.
"""
from __future__ import annotations

import torch

from joint_admm import Metric
from joint_qs_free import admm_h_on
from joint_qs_v3 import project_free, refit_scales_f


def q_free_scale(eng, W, wbits, groupsize, alpha_min=0.70, iters=300, eval_every=25, inner=3, percdamp=0.01):
    """Devuelve dict con Q (mejor candidato), f_best, f_admmh (arranque) y best_stage."""
    maxq = 2 ** wbits - 1
    met = Metric(None, eng.H.float(), W.device, percdamp, col_scale=True)
    d = met.d
    rho0, gamma, rho_every = 0.1, 1.1, 3
    if met.cond > 5e4:
        rho0, gamma = (0.01 if met.cond > 3e5 else 0.05), 1.05
    Q0, s0, z0 = admm_h_on(eng, W, wbits, groupsize, alpha_min)
    sg, zg = s0[:, ::groupsize].clone(), z0[:, ::groupsize].clone()
    best = {"f": met.f((Q0 - W) * d), "stage": "admm_h", "Q": Q0.clone()}
    f_start = best["f"]

    def consider(Qu, stage):
        fv = met.f((Qu - W) * d)
        if fv < best["f"]:
            best.update(f=fv, stage=stage, Q=Qu.clone())

    T = W * d
    DQ, K, sg, zg = project_free(T.clone(), d, sg, zg, maxq, groupsize, inner)
    VQ = torch.zeros_like(W)
    rho = rho0
    for it in range(iters):
        Qc = met.sylvester(met.apply(T) + rho * DQ - VQ, rho)
        DQ, K, sg, zg = project_free(Qc + VQ / rho, d, sg, zg, maxq, groupsize, inner)
        VQ = VQ + rho * (Qc - DQ)
        if (it + 1) % eval_every == 0 or it == iters - 1:
            consider(DQ / d, "joint")
            ref = refit_scales_f(met, d, K, W, groupsize)
            if ref is not None:
                consider(ref[2], "joint_refit")
        if (it + 1) % rho_every == 0:
            rho *= gamma
    return {"Q": best["Q"], "f_best": best["f"], "f_admmh": f_start, "best_stage": best["stage"]}
