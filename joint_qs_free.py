#!/usr/bin/env python3
"""
ADMM conjunto de Q + S como método completo, sin el tubo (2026-11-20).
Diferencias con joint_qs.py:
  1. Arranque sin tubo: S0 = los k de mayor |W_ij| d_j (d_j = sqrt(diag H) amortiguada y normalizada), valores a
     s_val_bits; Q0 = ADMM-H sobre W - S0 (misma búsqueda de escala que la referencia).
  2. La grilla sigue a S: cada eval_every iteraciones, con el soporte de S de ese momento, escala y cero de cada grupo
     se recalculan con la búsqueda de ADMM-H (α en [α_min, 1.05] del mín y máx de W - S, error pesado por diag(H)),
     y el dual se corrige V_Q += ρ (Π_viejo(Y_Q) - Π_nuevo(Y_Q)) para que la discrepancia acumulada siga en la grilla.
  3. Al final, ADMM-H sobre W - S del mejor candidato (Q con el cuantizador de la referencia y S del ADMM).
El resto (coordenadas escaladas, regla de ρ de ADMM-Q, Gauss-Seidel Q -> S, top-k en coordenadas escaladas, candidato
con S a s_val_bits, guardar el mejor) es como joint_qs.py.
"""
from __future__ import annotations
from typing import Any, Dict

import torch

from engine import quantize_sparse_unstructured
from joint_admm import Metric, _project_grid, _topk_project


def hessian_grid(eng, T: torch.Tensor, wbits: int, groupsize: int, alpha_min: float):
    """Escala y cero (m x n) por la búsqueda de ADMM-H sobre el target T."""
    s = torch.empty_like(T)
    z = torch.empty_like(T)
    steps = round(16 * (1.05 - alpha_min) / 0.35)
    for g0 in range(0, T.shape[1], groupsize):
        g1 = min(g0 + groupsize, T.shape[1])
        s_g, z_g, _ = eng._find_optimal_group_params(T[:, g0:g1], wbits, eng.H[g0:g1, g0:g1].float(),
                                                     grid_search_steps=steps, alpha_min=alpha_min)
        s[:, g0:g1], z[:, g0:g1] = s_g.unsqueeze(1), z_g.unsqueeze(1)
    return s, z


def admm_h_on(eng, T: torch.Tensor, wbits: int, groupsize: int, alpha_min: float):
    """ADMM-H (run_admmq con escala hessiana) sobre el target T, sin tocar el motor fuera de la llamada."""
    W_saved = eng.W_orig
    eng.W_orig = T.to(W_saved.dtype)
    try:
        res = eng.run_admmq(wbits=wbits, groupsize=groupsize, scale="hessian", alpha_min=alpha_min)
    finally:
        eng.W_orig = W_saved
    return res["W_approx"].to(T), res["Q_scale"].to(T), res["Q_zero_grid"].to(T)


def naive_S(eng, W: torch.Tensor, d: torch.Tensor, k: int, s_val_bits: int) -> torch.Tensor:
    S = _topk_project(W * d, k) / d
    return quantize_sparse_unstructured(S, S != 0, eng.H, s_val_bits) if s_val_bits < 16 else S


def joint_qs_free(eng, W: torch.Tensor, k: int, wbits: int, groupsize: int, s_val_bits: int = 4,
                  alpha_min: float = 0.70, iters: int = 300, eval_every: int = 25, percdamp: float = 0.01
                  ) -> Dict[str, Any]:
    maxq = 2 ** wbits - 1
    met = Metric(None, eng.H.float(), W.device, percdamp, col_scale=True)
    d = met.d
    rho0, gamma, rho_every = 0.1, 1.1, 3
    if met.cond > 5e4:
        rho0, gamma = (0.01 if met.cond > 3e5 else 0.05), 1.05

    def f_of(Qu, Su):
        return met.f((Qu + Su - W) * d)

    def quant_S(Su):
        return quantize_sparse_unstructured(Su, Su != 0, eng.H, s_val_bits) if s_val_bits < 16 else Su.clone()

    def proj_Q(Y, s_, z_):
        return _project_grid(Y / d, s_, z_, maxq) * d

    # ---- Arranque ingenuo ----
    S0 = naive_S(eng, W, d, k, s_val_bits)
    Q0, s, z = admm_h_on(eng, W - S0, wbits, groupsize, alpha_min)
    f_naive = f_of(Q0, S0)
    best = {"f": f_naive, "Q": Q0.clone(), "S": S0.clone(), "stage": "naive", "it": -1}
    history = [{"it": -1, "stage": "naive", "f": f_naive}]

    def consider(Qu, Su, it, stage, **extra):
        fv = f_of(Qu, Su)
        history.append({"it": it, "stage": stage, "f": fv, **extra})
        if fv < best["f"]:
            best.update(f=fv, Q=Qu.clone(), S=Su.clone(), it=it, stage=stage)

    # ---- ADMM conjunto con la grilla que sigue a S ----
    Ws = W * d
    Sc, DS = S0 * d, S0 * d
    Qc = Ws - Sc
    DQ = proj_Q(Qc, s, z)
    VQ, VS = torch.zeros_like(W), torch.zeros_like(W)
    rho = rho0
    n_regrid = 0
    for it in range(iters):
        Qc = met.sylvester(met.apply(Ws - Sc) + rho * DQ - VQ, rho)
        Sc = met.sylvester(met.apply(Ws - Qc) + rho * DS - VS, rho)
        DS = _topk_project(Sc + VS / rho, k)
        YQ = Qc + VQ / rho
        evaluate = (it + 1) % eval_every == 0 or it == iters - 1
        if evaluate:
            s_new, z_new = hessian_grid(eng, W - DS / d, wbits, groupsize, alpha_min)
            VQ = VQ + rho * (proj_Q(YQ, s, z) - proj_Q(YQ, s_new, z_new))
            s, z = s_new, z_new
            n_regrid += 1
            YQ = Qc + VQ / rho
        DQ = proj_Q(YQ, s, z)
        VS = VS + rho * (Sc - DS)
        VQ = VQ + rho * (Qc - DQ)
        if evaluate:
            Sq = quant_S(DS / d)
            consider(DQ / d, Sq, it, "joint", f_cont=met.f(Qc + Sc - Ws), rho=rho,
                     S_moved=float(((DS != 0) != (S0 != 0)).sum()) / max(k, 1))
        if (it + 1) % rho_every == 0:
            rho *= gamma
    phase_f = min(h["f"] for h in history if h["stage"] == "joint")

    # ---- Final: ADMM-H sobre W - S del mejor candidato ----
    S_best = best["S"].clone()
    Qf, _, _ = admm_h_on(eng, W - S_best, wbits, groupsize, alpha_min)
    consider(Qf, S_best, iters, "final_admmh")
    return {"Q": best["Q"], "S": best["S"], "f_naive": f_naive, "f_phase": phase_f, "f_best": best["f"],
            "best_stage": best["stage"], "best_it": best["it"], "cond": met.cond, "n_regrid": n_regrid,
            "S_naive": S0, "history": history, "metric": met}
