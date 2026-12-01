#!/usr/bin/env python3
"""
ADMM conjunto para Q + S, sin L (2026-11-20).
Motivo: en joint_diag --parts (11-20) la brecha entre la copia continua y el candidato factible del ADMM de Q + L + S
salía de cuantizar L a 3 bits (x7.2); las proyecciones de S costaban x1.00 (top-k) y x1.05 (valores a 4 bits).
Sin L, el ADMM de Q y S juntas no debería tener esa trampa.

Por matriz, con E = W - Q - S y la vara H_w (la H del motor, la misma de ADMM-H):

    min f(E) = tr(E H E^T)   sujeto a  Q en la grilla (escala y cero entero por fila y grupo),  ||S||_0 <= k.

Copias continuas Qc y Sc, proyecciones D_Q (grilla) y D_S (los k mayores), duales V_Q y V_S. Todo en coordenadas
escaladas X·diag(d), d = sqrt(diag H) (escalado de ADMM-Q), con la regla de ρ de ADMM-Q (cada 3 iteraciones; con
cond(H) > 5e4, ρ0 = 0.05 o 0.01 y factor 1.05, más búsqueda por pares al final). Por iteración, Gauss-Seidel:
  Qc  <- (H + ρ I)^-1 [H (W - Sc) + ρ D_Q - V_Q]        (paso W de ADMM-Q con target W - Sc)
  Sc  <- (H + ρ I)^-1 [H (W - Qc) + ρ D_S - V_S]
  D_Q <- grilla(Qc + V_Q/ρ);  D_S <- top-k(Sc + V_S/ρ)  (top-k en coordenadas escaladas: por |S|·d)
  V   <- V + ρ (copia - proyección)
Refresco de grilla una vez en la iteración 100 (como joint_admm). Candidato factible cada eval_every: D_Q + D_S con
valores cuantizados a s_val_bits (quantize_sparse_unstructured con la H del motor, como el tubo). Se guarda el mejor
por f, empezando por el arranque. Después, Q sola con S del mejor candidato fija (ADMM-Q desde W - S, más pares).

Diagnóstico por evaluación: f de la copia continua y f al pasar una sola pieza a factible (Q a la grilla, S top-k,
S top-k cuantizada).
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, Dict

import torch

from engine import quantize_sparse_unstructured
from joint_admm import Metric, _grid_from_minmax, _project_grid, _topk_project


def joint_qs(eng, W: torch.Tensor, Q0: torch.Tensor, scale0: torch.Tensor, zero0: torch.Tensor, S0: torch.Tensor,
             k: int, wbits: int, groupsize: int, s_val_bits: int = 4, freeze_S: bool = False, iters: int = 300,
             polish_iters: int = 300, eval_every: int = 25, refresh_at: int = 100, percdamp: float = 0.01
             ) -> Dict[str, Any]:
    """Q0, scale0, zero0 (m x n): salida de ADMM-H sobre W - S0. S0: del tubo, ya cuantizada. freeze_S: control (solo Q).
    Devuelve el mejor estado factible por f, el historial y los diagnósticos."""
    n = W.shape[1]
    maxq = 2 ** wbits - 1
    met = Metric(None, eng.H.float(), W.device, percdamp, col_scale=True)
    d = met.d
    rho0, gamma, rho_every, pairswap = 0.1, 1.1, 3, False
    if met.cond > 5e4:
        rho0, gamma, pairswap = (0.01 if met.cond > 3e5 else 0.05), 1.05, True

    def proj_Q(Y, s_, z_):
        return _project_grid(Y / d, s_, z_, maxq) * d

    def f_of(Qu, Su):
        """f del estado en unidades de W."""
        return met.f((Qu + Su - W) * d)

    def quant_S(Su):
        return quantize_sparse_unstructured(Su, Su != 0, eng.H, s_val_bits) if s_val_bits < 16 else Su.clone()

    def do_pairswap(Qu, Su, s_, z_):
        admm_dir = str(Path(__file__).resolve().parent / "external" / "admm-q")
        if admm_dir not in sys.path:
            sys.path.insert(0, admm_dir)
        import solvers  # type: ignore
        Qp, _ = solvers.pairswap_batched(W - Su, eng.H.float(), s_, z_, maxq=maxq, sym=False, groupsize=groupsize,
                                         D_init=Qu.clone(), n_pairs=n, label="joint_qs")
        return Qp.to(W)

    s, z = scale0.clone(), zero0.clone()
    f0 = f_of(Q0, S0)
    best = {"f": f0, "Q": Q0.clone(), "S": S0.clone(), "s": s.clone(), "z": z.clone(), "it": -1, "stage": "init"}
    history = [{"it": -1, "stage": "init", "f": f0}]

    def consider(Qu, Su, s_, z_, it, stage, **extra):
        fv = f_of(Qu, Su)
        history.append({"it": it, "stage": stage, "f": fv, **extra})
        if fv < best["f"]:
            best.update(f=fv, Q=Qu.clone(), S=Su.clone(), s=s_.clone(), z=z_.clone(), it=it, stage=stage)

    # ---- ADMM conjunto de Q y S (coordenadas escaladas) ----
    Ws = W * d
    Sc, DS = S0 * d, S0 * d
    Qc = Ws - Sc
    DQ = proj_Q(Qc, s, z)
    VQ, VS = torch.zeros_like(W), torch.zeros_like(W)
    upd_S = k > 0 and not freeze_S
    refreshed = None
    rho = rho0
    last = None
    for it in range(iters):
        Qc = met.sylvester(met.apply(Ws - Sc) + rho * DQ - VQ, rho)
        if upd_S:
            Sc = met.sylvester(met.apply(Ws - Qc) + rho * DS - VS, rho)
        YQ = Qc + VQ / rho
        if it == refresh_at:
            s_new, z_new = _grid_from_minmax(YQ / d, groupsize, maxq)
            D_old, D_new = proj_Q(YQ, s, z), proj_Q(YQ, s_new, z_new)
            refreshed = bool((YQ - D_new).pow(2).sum() < (YQ - D_old).pow(2).sum())
            if refreshed:
                VQ = VQ + rho * (D_old - D_new)
                s, z = s_new, z_new
                YQ = Qc + VQ / rho
        DQ = proj_Q(YQ, s, z)
        if upd_S:
            DS = _topk_project(Sc + VS / rho, k)
            VS = VS + rho * (Sc - DS)
        VQ = VQ + rho * (Qc - DQ)
        if (it + 1) % eval_every == 0 or it == iters - 1:
            Sq = quant_S(DS / d) if upd_S else S0
            f_cont = met.f(Qc + Sc - Ws)
            parts = {"Q_proj": met.f(DQ + Sc - Ws), "S_topk": met.f(Qc + DS - Ws),
                     "S_topk_quant": met.f(Qc + Sq * d - Ws),
                     "Q_cont_dist": float((Qc - DQ).pow(2).sum() / Qc.pow(2).sum()),
                     "S_moved": float(((DS != 0) != (S0 != 0)).sum()) / max(int((S0 != 0).sum()), 1)}
            last = (DQ / d, Sq, s.clone(), z.clone())
            consider(*last, it, "joint", f_cont=f_cont, parts=parts, rho=rho)
        if (it + 1) % rho_every == 0:
            rho *= gamma
    if pairswap and last is not None:
        consider(do_pairswap(*last), *last[1:], iters, "joint_ps")
    phase_f = min(h["f"] for h in history if h["stage"] in ("joint", "joint_ps"))

    # ---- Q sola con S del mejor candidato fija (ADMM-Q desde W - S) ----
    Sf, s, z = best["S"], best["s"], best["z"]
    T = (W - Sf) * d
    Qc, VQ = T.clone(), torch.zeros_like(W)
    DQ = proj_Q(Qc, s, z)
    rho = rho0
    for it in range(polish_iters):
        Qc = met.sylvester(met.apply(T) + rho * DQ - VQ, rho)
        DQ = proj_Q(Qc + VQ / rho, s, z)
        VQ = VQ + rho * (Qc - DQ)
        if (it + 1) % eval_every == 0 or it == polish_iters - 1:
            consider(DQ / d, Sf, s, z, it, "polish")
        if (it + 1) % rho_every == 0:
            rho *= gamma
    if pairswap:
        consider(do_pairswap(DQ / d, Sf, s, z), Sf, s, z, polish_iters, "polish_ps")

    Qb, Sb, sb, zb = best["Q"], best["S"], best["s"], best["z"]
    Kb = torch.round(Qb / sb + zb).clamp(0, maxq)
    assert (sb * (Kb - zb) - Qb).abs().max() <= 1e-3 * sb.abs().max(), "Q no está en su grilla"
    return {"W_approx": Qb + Sb, "Q": Qb, "S": Sb, "Q_idx": Kb - zb, "Q_zero": zb, "Q_scale": sb,
            "f_init": f0, "f_best": best["f"], "f_phase": phase_f, "best_stage": best["stage"], "best_it": best["it"],
            "refreshed": refreshed, "cond": met.cond, "pairswap": pairswap, "nnz_S": int((Sb != 0).sum()),
            "history": history}
