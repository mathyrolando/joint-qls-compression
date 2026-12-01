#!/usr/bin/env python3
"""
ADMM conjunto para Q + L + S (2026-11-19).

Por matriz, con E = W - Q - L - S (filas = canales de salida):

    min f(E) = tr(A E H E^T)   sujeto a  Q en la grilla (escala y cero entero por fila y grupo),
                                         rank L <= r,  ||S||_0 <= k.

  vara "hw":   A = I, H = H_w amortiguada (la H del motor con pesos por token, la misma que minimiza ADMM-H).
  vara "kfac": A = E_t[g g^T], H = E_t[x x^T] de la muestra por token del modelo original (alternate.kfac_stats,
               32 secuencias), amortiguadas como la H del motor. Aproxima la Fisher por token (kfac_check.py).

A y H se normalizan a diagonal media 1 (el minimizador no cambia; ρ queda en la misma escala que en ADMM-Q).

Partición (ADMM-Q para Q, 3BASiL para S y L): copias continuas Qc y Sc con Qc = D_Q (en la grilla) y Sc = D_S
(k entradas), duales V_Q y V_S, penalidad ρ_t = ρ0 γ^t. Por iteración, Gauss-Seidel:
  Qc  <- Sylvester  A Qc H + ρ Qc = A (W - L - Sc) H + ρ D_Q - V_Q
         (base propia de A y de H: división elemento a elemento por λA_i λH_j + ρ; con A = I es el paso W de ADMM-Q)
  Sc  <- la misma forma con W - L - Qc
  L   <- A^-1/2 P_r(A^1/2 (W - Qc - Sc) H^1/2) H^-1/2   (SVD blanqueada de los dos lados; con A = I, 3BASiL ec. 4)
  D_Q <- redondeo de Qc + V_Q/ρ a la grilla; D_S <- los k mayores en módulo de Sc + V_S/ρ
  V   <- V + ρ (copia - proyección)
Refresco de grilla una vez (ADMM-Q, ap. B): escala y cero por mín y máx de Qc + V_Q/ρ, aceptado solo si acerca la
proyección, con la corrección del dual V_Q += ρ (D_viejo - D_nuevo).

Candidatos factibles cada `eval_every` iteraciones: D_Q + L cuantizada (l_bits) + S cuantizada (s_val_bits, mismo
soporte). Se guarda el mejor por f, empezando por el punto de partida (tubo + ADMM-H), así que por matriz nunca
empeora en su propia vara. Al final, con L y S del mejor candidato fijas, un ADMM solo en Q absorbe el error de
cuantizar L y S. Los bits no cambian: mismos b, g, r, l_bits, k y s_val_bits.

Diagnóstico (11-19, joint_diag.py): style="admmq" copia lo que ADMM-H tiene y la versión original no. (1) Escalado
diagonal de ADMM-Q: todo se resuelve en coordenadas X·diag(d), d = sqrt(diag H), así que la penalidad ρ pesa cada
columna por d² y H queda con diagonal 1 (f no cambia; el top-k de S pasa a ser por |S|·d). (2) ρ sube cada 3
iteraciones y, si cond(H) > 5e4, arranca en 0.05 (0.01 si > 3e5) con factor 1.05. (3) Búsqueda por pares de ADMM-Q
(pairswap_batched) sobre la Q final de la fase conjunta y del ajuste. start="target" arranca la copia continua de Q
en W - L - S, como ADMM-Q, en vez de en Q0. freeze_LS deja L y S en su valor de partida (control: debe igualar a
ADMM-H). El historial guarda f de la copia continua (f_cont) además de la del candidato factible.

Límites: no reparte bits, la convergencia de ADMM sale de ρ -> ∞ y no garantiza óptimo, y la cuantización de
los factores de L y de los valores de S usa la H del motor (H_w), no la vara de Kronecker.
"""
from __future__ import annotations
from typing import Any, Dict, Optional

import torch

from engine import quantize_lowrank_factors, quantize_sparse_unstructured


def _damp(M: torch.Tensor, percdamp: float) -> torch.Tensor:
    M = M.clone()
    d = torch.diagonal(M)
    dead = d <= 0
    d[dead] = 1.0
    d.add_(percdamp * d.mean())
    return M


def _eig(M: torch.Tensor):
    """Autodescomposición en CPU y float64 (mismo criterio que la eigh grande del motor)."""
    lam, U = torch.linalg.eigh(M.detach().to("cpu", torch.float64))
    return lam.clamp(min=1e-12), U


class Metric:
    """f(E) = tr(A E H E^T) con A y H normalizadas; A = None es la identidad."""

    def __init__(self, A: Optional[torch.Tensor], H: torch.Tensor, dev, percdamp: float = 0.01,
                 col_scale: bool = False):
        Hd = _damp(H.double(), percdamp)
        Hd = Hd / Hd.diagonal().mean()
        # col_scale: coordenadas X·diag(d) con d = sqrt(diag H) (escalado de ADMM-Q); f(E·d) en H' = f(E) en H
        d = Hd.diagonal().sqrt() if col_scale else torch.ones(Hd.shape[0], dtype=Hd.dtype, device=Hd.device)
        Hd = Hd / torch.outer(d, d)
        self.d = d.to(dev, torch.float32)
        lamH, UH = _eig(Hd)
        self.cond = float(lamH[-1] / lamH[0])
        self.H = Hd.to(dev, torch.float32)
        self.UH, self.lamH = UH.to(dev, torch.float32), lamH.to(dev, torch.float32)
        self.Hh = (UH * lamH.sqrt()) @ UH.t()
        self.Hih = (UH / lamH.sqrt()) @ UH.t()
        self.Hh, self.Hih = self.Hh.to(dev, torch.float32), self.Hih.to(dev, torch.float32)
        if A is None:
            self.A = None
        else:
            Ad = _damp(A.double(), percdamp)
            Ad = Ad / Ad.diagonal().mean()
            lamA, UA = _eig(Ad)
            self.A = Ad.to(dev, torch.float32)
            self.UA, self.lamA = UA.to(dev, torch.float32), lamA.to(dev, torch.float32)
            self.Ah = ((UA * lamA.sqrt()) @ UA.t()).to(dev, torch.float32)
            self.Aih = ((UA / lamA.sqrt()) @ UA.t()).to(dev, torch.float32)

    def apply(self, X: torch.Tensor) -> torch.Tensor:
        """A X H."""
        XH = X @ self.H
        return XH if self.A is None else self.A @ XH

    def f(self, E: torch.Tensor) -> float:
        return float((self.apply(E) * E).sum())

    def sylvester(self, R: torch.Tensor, rho: float) -> torch.Tensor:
        """X con A X H + ρ X = R."""
        if self.A is None:
            Y = (R @ self.UH) / (self.lamH.unsqueeze(0) + rho)
            return Y @ self.UH.t()
        Y = self.UA.t() @ R @ self.UH
        Y = Y / (self.lamA.unsqueeze(1) * self.lamH.unsqueeze(0) + rho)
        return self.UA @ Y @ self.UH.t()

    def lowrank(self, R: torch.Tensor, rank: int):
        """U (m x r), V (n x r) con U V^T = argmin de rango r de f(L - R)."""
        M = R @ self.Hh if self.A is None else self.Ah @ R @ self.Hh
        u, s, v = torch.svd_lowrank(M, q=min(rank + 10, min(M.shape)), niter=4)
        u, s, v = u[:, :rank], s[:rank], v[:, :rank]
        rs = s.sqrt().unsqueeze(0)
        U = u * rs if self.A is None else self.Aih @ (u * rs)
        V = self.Hih @ (v * rs)
        return U, V


def _project_grid(Y: torch.Tensor, s: torch.Tensor, z: torch.Tensor, maxq: int) -> torch.Tensor:
    return s * (torch.round(Y / s + z).clamp(0, maxq) - z)


def _grid_from_minmax(Y: torch.Tensor, groupsize: int, maxq: int):
    m, n = Y.shape
    G = -(-n // groupsize)
    pad = G * groupsize - n
    Yp = torch.nn.functional.pad(Y, (0, pad), value=float("nan")).view(m, G, groupsize) if pad else Y.view(m, G, groupsize)
    lo = torch.nan_to_num(Yp, nan=float("inf")).amin(2).clamp(max=0)
    hi = torch.nan_to_num(Yp, nan=float("-inf")).amax(2).clamp(min=0)
    s = ((hi - lo) / maxq).clamp(min=1e-12)
    z = torch.round(-lo / s).clamp(0, maxq)
    grp = torch.arange(n, device=Y.device) // groupsize
    return s[:, grp], z[:, grp]


def _topk_project(Y: torch.Tensor, k: int) -> torch.Tensor:
    D = torch.zeros_like(Y)
    if k > 0:
        idx = Y.abs().flatten().topk(k).indices
        D.view(-1)[idx] = Y.view(-1)[idx]
    return D


def joint_admm(
    eng,
    W: torch.Tensor,
    Q0: torch.Tensor,
    scale0: torch.Tensor,
    zero0: torch.Tensor,
    L0: torch.Tensor,
    S0: torch.Tensor,
    k: int,
    wbits: int,
    groupsize: int,
    rank: int,
    l_bits: int = 3,
    scale_dim_l: str = "col",
    s_val_bits: int = 4,
    vara: str = "hw",
    tokens: Optional[Dict[str, torch.Tensor]] = None,
    iters: int = 300,
    rho0: float = 0.1,
    gamma: float = 1.1,
    refresh_at: int = 100,
    eval_every: int = 25,
    polish_iters: int = 300,
    percdamp: float = 0.01,
    style: str = "mine",
    start: str = "q0",
    freeze_LS: bool = False,
    trace_parts: bool = False,
) -> Dict[str, Any]:
    """Q0, scale0, zero0 (m x n): salida de ADMM-H (Q0 en su grilla, zero entero). L0, S0: del tubo, ya cuantizadas.
    Devuelve el mejor estado factible por f y diagnósticos."""
    dev = W.device
    m, n = W.shape
    maxq = 2 ** wbits - 1
    admmq = style == "admmq"
    rho_every, pairswap = 1, False
    if vara == "hw":
        met = Metric(None, eng.H.float(), dev, percdamp, col_scale=admmq)
    elif vara == "kfac":
        if tokens is None:
            raise ValueError("vara='kfac' necesita la muestra por token (alt_fisher en el pipeline)")
        from alternate import kfac_stats
        A_k, H_k = kfac_stats({kk: v.to(dev) for kk, v in tokens.items() if kk in ("X", "G")})
        met = Metric(A_k, H_k, dev, percdamp, col_scale=admmq)
        del A_k, H_k
    else:
        raise ValueError(f"vara desconocida: {vara}")

    if admmq:
        # Regla de ADMM-Q (solvers.ADMM_quantize): ρ cada 3 iteraciones; con H mal condicionada, ρ chico y pares
        rho_every = 3
        if met.cond > 5e4:
            rho0, gamma, pairswap = (0.01 if met.cond > 3e5 else 0.05), 1.05, True
    d = met.d
    sc_ = lambda X: X * d          # a coordenadas escaladas
    us_ = lambda X: X / d          # de vuelta
    s, z = scale0.clone(), zero0.clone()
    mask0 = S0 != 0

    def proj_Q(Y, s_, z_):
        return _project_grid(Y / d, s_, z_, maxq) * d

    def do_pairswap(Qf, Lq, Sq, s_, z_):
        import sys
        from pathlib import Path
        admm_dir = str(Path(__file__).resolve().parent / "external" / "admm-q")
        if admm_dir not in sys.path:
            sys.path.insert(0, admm_dir)
        import solvers  # type: ignore
        Qp, _ = solvers.pairswap_batched(W - Lq - Sq, eng.H.float(), s_, z_, maxq=maxq, sym=False,
                                         groupsize=groupsize, D_init=Qf.clone(), n_pairs=n, label="joint")
        return Qp.to(W)

    def quantize_LS(L_U, L_V, Sc_vals):
        if L_U is None:
            Lq = torch.zeros_like(W)
        elif l_bits >= 16:
            Lq = L_U @ L_V.t()
        else:
            U_q, V_q = quantize_lowrank_factors(L_U, L_V, eng.H, l_bits, scale_dim=scale_dim_l, method="hessian")
            Lq = U_q @ V_q.t()
        msk = Sc_vals != 0
        Sq = quantize_sparse_unstructured(Sc_vals, msk, eng.H, s_val_bits) if s_val_bits < 16 else Sc_vals.clone()
        return Lq, Sq

    f0 = met.f(sc_(Q0 + L0 + S0 - W))
    best = {"f": f0, "Q": Q0.clone(), "L": L0.clone(), "S": S0.clone(), "s": s.clone(), "z": z.clone(),
            "it": -1, "stage": "init"}
    history = [{"it": -1, "f": f0}]

    def consider(Qf, Lq, Sq, s_, z_, it, stage, f_cont=None):
        fv = met.f(sc_(Qf + Lq + Sq - W))
        history.append({"it": it, "stage": stage, "f": fv, **({"f_cont": f_cont} if f_cont is not None else {})})
        if fv < best["f"]:
            best.update(f=fv, Q=Qf.clone(), L=Lq.clone(), S=Sq.clone(), s=s_.clone(), z=z_.clone(), it=it, stage=stage)

    # ---- ADMM conjunto (todo en coordenadas escaladas; con style="mine", d = 1) ----
    Ws = sc_(W)
    L = sc_(L0)
    Sc, DS = sc_(S0), sc_(S0)
    if start == "target":
        Qc = sc_(W - L0 - S0)
        DQ = proj_Q(Qc, s, z)
    else:
        Qc, DQ = sc_(Q0), sc_(Q0)
    L_U = L_V = None
    VQ, VS = torch.zeros_like(W), torch.zeros_like(W)
    upd_S, upd_L = k > 0 and not freeze_LS, rank > 0 and not freeze_LS
    refreshed = None
    rho = rho0
    last = None
    for it in range(iters):
        Qc = met.sylvester(met.apply(Ws - L - Sc) + rho * DQ - VQ, rho)
        if upd_S:
            Sc = met.sylvester(met.apply(Ws - L - Qc) + rho * DS - VS, rho)
        if upd_L:
            L_U, L_V = met.lowrank(Ws - Qc - Sc, rank)
            L = L_U @ L_V.t()
        YQ = Qc + VQ / rho
        if it == refresh_at:
            s_new, z_new = _grid_from_minmax(YQ / d, groupsize, maxq)
            D_old = proj_Q(YQ, s, z)
            D_new = proj_Q(YQ, s_new, z_new)
            refreshed = bool((YQ - D_new).pow(2).sum() < (YQ - D_old).pow(2).sum())
            if refreshed:
                VQ = VQ + rho * (D_old - D_new)
                s, z = s_new, z_new
                YQ = Qc + VQ / rho
        DQ = proj_Q(YQ, s, z)
        if upd_S:
            DS = _topk_project(Sc + VS / rho, k)
        VQ = VQ + rho * (Qc - DQ)
        if upd_S:
            VS = VS + rho * (Sc - DS)
        if (it + 1) % eval_every == 0 or it == iters - 1:
            if upd_L or upd_S:
                Lq, Sq = quantize_LS(L_U, us_(L_V.t()).t() if L_U is not None else None, us_(DS))
            else:
                Lq, Sq = L0, S0
            Lq = Lq if upd_L else L0
            Sq = Sq if upd_S else S0
            last = (us_(DQ), Lq, Sq, s.clone(), z.clone())
            f_cont = met.f(Qc + L + Sc - Ws)
            consider(*last, it, "joint", f_cont=f_cont)
            if trace_parts:
                # De la copia continua al candidato factible, cambiando una pieza por vez (joint_diag --parts)
                Lqs, Sqs = sc_(Lq), sc_(Sq)
                history[-1]["parts"] = {
                    "Q_proj": met.f(DQ + L + Sc - Ws),
                    "S_topk": met.f(Qc + L + DS - Ws),
                    "S_topk_quant": met.f(Qc + L + Sqs - Ws),
                    "L_quant": met.f(Qc + Lqs + Sc - Ws),
                    "Q_proj_S_topk": met.f(DQ + L + DS - Ws),
                    "Q_proj_S_topk_L_quant": met.f(DQ + Lqs + DS - Ws),
                    "Q_cont_dist": float((Qc - DQ).pow(2).sum() / Qc.pow(2).sum()),
                    "S_cont_dist": float((Sc - DS).pow(2).sum() / Sc.pow(2).sum().clamp(min=1e-30)),
                }
        if (it + 1) % rho_every == 0:
            rho *= gamma
    if pairswap and last is not None:
        consider(do_pairswap(*last), *last[1:], iters, "joint_ps")

    # ---- ADMM solo en Q con L y S del mejor candidato fijas (absorbe su cuantización) ----
    Lf, Sf = best["L"], best["S"]
    s, z = best["s"], best["z"]
    T = sc_(W - Lf - Sf)
    if start == "target":
        Qc = T.clone()
        DQ = proj_Q(Qc, s, z)
    else:
        Qc, DQ = sc_(best["Q"]), sc_(best["Q"])
    VQ = torch.zeros_like(W)
    rho = rho0
    for it in range(polish_iters):
        Qc = met.sylvester(met.apply(T) + rho * DQ - VQ, rho)
        DQ = proj_Q(Qc + VQ / rho, s, z)
        VQ = VQ + rho * (Qc - DQ)
        if (it + 1) % eval_every == 0 or it == polish_iters - 1:
            consider(us_(DQ), Lf, Sf, s, z, it, "polish")
        if (it + 1) % rho_every == 0:
            rho *= gamma
    if pairswap:
        consider(do_pairswap(us_(DQ), Lf, Sf, s, z), Lf, Sf, s, z, polish_iters, "polish_ps")

    Qb, Lb, Sb, sb, zb = best["Q"], best["L"], best["S"], best["s"], best["z"]
    Kb = torch.round(Qb / sb + zb).clamp(0, maxq)
    assert (sb * (Kb - zb) - Qb).abs().max() <= 1e-3 * sb.abs().max(), "Q no está en su grilla"
    support_kept = float(((Sb != 0) & mask0).sum()) / max(int(mask0.sum()), 1)
    fis = {}
    if tokens is not None:
        # Diagnóstico: Fisher por token en la muestra (la misma que estima A y H en la vara kfac, así que para ese
        # brazo es dentro de la muestra)
        from alternate import fisher_obj
        tk = {kk: v.to(dev) for kk, v in tokens.items()}
        fis = {"joint_fisher_init": fisher_obj(Q0 + L0 + S0 - W, tk), "joint_fisher": fisher_obj(Qb + Lb + Sb - W, tk)}
    return {
        "W_approx": Qb + Lb + Sb, "Q": Qb, "L": Lb, "S": Sb,
        "Q_idx": Kb - zb, "Q_zero": zb, "Q_scale": sb,
        "joint_f_init": f0, "joint_f": best["f"], "joint_best_it": best["it"], "joint_best_stage": best["stage"],
        "joint_refreshed": refreshed, "joint_cond": met.cond, "joint_pairswap": pairswap,
        "joint_phase_f": min((h["f"] for h in history if h.get("stage") in ("joint", "joint_ps")), default=None), "joint_support_kept": support_kept, "joint_history": history, **fis,
    }
