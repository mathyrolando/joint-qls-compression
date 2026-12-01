#!/usr/bin/env python3
"""
ADMM conjunto de Q + S con la escala y el cero de cada grupo dentro de la proyección de Q
(2026-11-20).

Problema:  min f(W - Q - S)  s.a.  Q_iG = s_iG (K_iG - z_iG), K entero en [0, 2^b - 1], s > 0, z real;  ||S||_0 <= k.

Igual que joint_qs_free.py (arranque por magnitud, coordenadas escaladas, regla de ρ de ADMM-Q, Gauss-Seidel Q -> S,
top-k en coordenadas escaladas, ADMM-H final como red de seguridad) salvo:
  - Proyección de Q al conjunto factible (unión de grillas): por fila y grupo, 3 alternancias entre redondear con
    (s, z) fijos y ajustar (s, c = -s z) por mínimos cuadrados pesados por d_j^2 (la norma de la penalidad) con K fijo.
    Arranca de la escala de la iteración anterior. Sin búsqueda externa de la grilla.
  - Candidato: con los K de la proyección y S cuantizada, (s, z) por mínimos cuadrados en la vara f (por fila, 2G
    parámetros con Gram Φ H Φ^T); se usa si baja f.
"""
from __future__ import annotations
from typing import Any, Dict

import torch

from engine import quantize_sparse_unstructured
from joint_admm import Metric, _project_grid, _topk_project
from joint_qs_free import admm_h_on, hessian_grid, naive_S


def _groups(X: torch.Tensor, groupsize: int) -> torch.Tensor:
    m, n = X.shape
    assert n % groupsize == 0, "n tiene que ser múltiplo del grupo"
    return X.view(m, n // groupsize, groupsize)


def _expand(sg: torch.Tensor, groupsize: int) -> torch.Tensor:
    return sg.repeat_interleave(groupsize, dim=1)


def project_free(Y: torch.Tensor, d: torch.Tensor, sg: torch.Tensor, zg: torch.Tensor, maxq: int, groupsize: int,
                 inner: int = 3):
    """Y en coordenadas escaladas. sg, zg: (m, G). Devuelve (D en coordenadas escaladas, K entero m x n, sg, zg)."""
    y = _groups(Y / d, groupsize)
    w = _groups((d * d).expand_as(Y), groupsize)
    Sw = w.sum(2)
    for _ in range(inner):
        K = torch.round(y / sg.unsqueeze(2) + zg.unsqueeze(2)).clamp(0, maxq)
        Sk, Skk = (w * K).sum(2), (w * K * K).sum(2)
        Sy, Sky = (w * y).sum(2), (w * K * y).sum(2)
        det = Sw * Skk - Sk * Sk
        a = (Sw * Sky - Sk * Sy) / det.clamp(min=1e-30)
        c = (Sy - a * Sk) / Sw
        ok = (det > 1e-12 * Sw * Skk.clamp(min=1e-30)) & (a > 0) & torch.isfinite(a) & torch.isfinite(c)
        sg = torch.where(ok, a, sg)
        zg = torch.where(ok, -c / a.clamp(min=1e-30), zg)
    K = torch.round(y / sg.unsqueeze(2) + zg.unsqueeze(2)).clamp(0, maxq)
    D = (sg.unsqueeze(2) * (K - zg.unsqueeze(2))).reshape(Y.shape) * d
    return D, K.reshape(Y.shape), sg, zg


def refit_scales_f(met: Metric, d: torch.Tensor, K: torch.Tensor, R: torch.Tensor, groupsize: int, ridge: float = 1e-8):
    """(s, z) por fila y grupo que minimizan f(R - Q) con Q = s (K - z) y K fijo. R en unidades de W.
    Devuelve (sg, zg, Q) o None si alguna escala sale no positiva (se descarta todo)."""
    m, n = K.shape
    G = n // groupsize
    grp = torch.arange(n, device=K.device) // groupsize
    feats = []
    for g in range(G):
        mk = (grp == g).to(K.dtype)
        feats.append(K * mk * d)                      # coeficiente de s_g
        feats.append(mk.expand(m, n) * d)             # coeficiente de c_g = -s_g z_g
    Hs = met.H
    Rs = R * d
    P = len(feats)
    FH = [F @ Hs for F in feats]
    gram = torch.empty(m, P, P, device=K.device, dtype=K.dtype)
    rhs = torch.empty(m, P, device=K.device, dtype=K.dtype)
    for p in range(P):
        rhs[:, p] = (FH[p] * Rs).sum(1)
        for q in range(p, P):
            v = (FH[p] * feats[q]).sum(1)
            gram[:, p, q] = v
            gram[:, q, p] = v
    del FH
    tr = gram.diagonal(dim1=1, dim2=2).mean(1, keepdim=True).unsqueeze(2)
    # Sistemas chicos (P x P por fila) en CPU: el solve en lote de float64 en ROCm dio "Memory access fault" (11-20)
    g64 = gram.double().cpu() + ridge * tr.double().cpu() * torch.eye(P, dtype=torch.float64)
    theta = torch.linalg.solve(g64, rhs.double().cpu().unsqueeze(2)).squeeze(2).to(K.device, K.dtype)
    a, c = theta[:, 0::2], theta[:, 1::2]
    if not bool((a > 0).all()) or not bool(torch.isfinite(theta).all()):
        return None
    sg, zg = a, -c / a
    Q = _expand(sg, groupsize) * (K - _expand(zg, groupsize))
    return sg, zg, Q


def joint_qs_v3(eng, W: torch.Tensor, k: int, wbits: int, groupsize: int, s_val_bits: int = 4,
                alpha_min: float = 0.70, iters: int = 300, eval_every: int = 25, inner: int = 3,
                percdamp: float = 0.01, use_admmh: bool = True) -> Dict[str, Any]:
    """use_admmh=False (2026-11-30): sin ADMM-H al arrancar ni al cerrar. La grilla inicial sale de la búsqueda de
    alpha de ADMM-H (hessian_grid) sobre W - S0 y Q0 es el redondeo con esa grilla."""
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

    # ---- Arranque ingenuo (igual que joint_qs_free) ----
    S0 = naive_S(eng, W, d, k, s_val_bits)
    if use_admmh:
        Q0, s0, z0 = admm_h_on(eng, W - S0, wbits, groupsize, alpha_min)
    else:
        s0, z0 = hessian_grid(eng, W - S0, wbits, groupsize, alpha_min)
        Q0 = _project_grid(W - S0, s0, z0, maxq)
    sg = s0[:, ::groupsize].clone()
    zg = z0[:, ::groupsize].clone()
    f_naive = f_of(Q0, S0)
    best = {"f": f_naive, "Q": Q0.clone(), "S": S0.clone(), "stage": "naive", "it": -1}
    history = [{"it": -1, "stage": "naive", "f": f_naive}]

    def consider(Qu, Su, it, stage, **extra):
        fv = f_of(Qu, Su)
        history.append({"it": it, "stage": stage, "f": fv, **extra})
        if fv < best["f"]:
            best.update(f=fv, Q=Qu.clone(), S=Su.clone(), it=it, stage=stage)
        return fv

    # ---- ADMM conjunto con la escala dentro de la proyección ----
    Ws = W * d
    Sc, DS = S0 * d, S0 * d
    Qc = Ws - Sc
    DQ, K, sg, zg = project_free(Qc, d, sg, zg, maxq, groupsize, inner)
    VQ, VS = torch.zeros_like(W), torch.zeros_like(W)
    rho = rho0
    n_refit_used = 0
    for it in range(iters):
        Qc = met.sylvester(met.apply(Ws - Sc) + rho * DQ - VQ, rho)
        Sc = met.sylvester(met.apply(Ws - Qc) + rho * DS - VS, rho)
        DS = _topk_project(Sc + VS / rho, k)
        DQ, K, sg, zg = project_free(Qc + VQ / rho, d, sg, zg, maxq, groupsize, inner)
        VS = VS + rho * (Sc - DS)
        VQ = VQ + rho * (Qc - DQ)
        if (it + 1) % eval_every == 0 or it == iters - 1:
            Sq = quant_S(DS / d)
            Qp = DQ / d
            f_proj = consider(Qp, Sq, it, "joint", f_cont=met.f(Qc + Sc - Ws), rho=rho,
                              S_moved=float(((DS != 0) != (S0 != 0)).sum()) / max(k, 1))
            ref = refit_scales_f(met, d, K, W - Sq, groupsize)
            if ref is not None:
                f_ref = consider(ref[2], Sq, it, "joint_refit")
                n_refit_used += int(f_ref < f_proj)
        if (it + 1) % rho_every == 0:
            rho *= gamma
    phase_f = min(h["f"] for h in history if h["stage"] in ("joint", "joint_refit"))

    # ---- Red de seguridad: ADMM-H sobre W - S del mejor candidato ----
    if use_admmh:
        S_best = best["S"].clone()
        Qf, _, _ = admm_h_on(eng, W - S_best, wbits, groupsize, alpha_min)
        consider(Qf, S_best, iters, "final_admmh")
    return {"Q": best["Q"], "S": best["S"], "f_naive": f_naive, "f_phase": phase_f, "f_best": best["f"],
            "best_stage": best["stage"], "best_it": best["it"], "cond": met.cond, "n_refit_used": n_refit_used,
            "S_naive": S0, "history": history, "metric": met}
