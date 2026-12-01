#!/usr/bin/env python3
"""
Alternancia Q + L + S con el cuantizador adentro del problema (sin modelo del error de Q).

Objetivo, el mismo que minimiza ADMM-H:  D(W^) = tr((W^ - W) H_d (W^ - W)^T),  H_d = H + damp I (la H del
motor; H_w si hay pesos por token).  W^ = Q + L + S con

    Q_ij = s_ig (K_ij - z_ig)      K entero en [0, 2^b - 1], escala s y cero entero z por fila y grupo
    L    = U V^T                   rango r, factores cuantizados a l_bits
    S                              soporte fijo (el que eligió el tubo), valores cuantizados a s_val_bits

Pasos, cada uno exacto en D con el resto fijo (salvo la cuantización de factores y de S, que se acepta si baja D):

  1. (s, z) con K, L, S fijos.  Por fila i, residuo R_i = W_i - L_i - S_i: primero (s, o) continuos con base
     [K_i o 1_g, 1_g]_g (2G incógnitas) para ubicar el cero, z = round(-o/s); después s con z fijo (G incógnitas).
     Mínimos cuadrados en la métrica H_d, cerrados.  El cero entero mantiene la grilla estándar que asumen ADMM-Q,
     pairswap (valida con round(d/s) + z) y la entropía de índices.
  2. L con Q, S fijos.  min_{rango r} ||(U V^T - R) L_H||_F con H_d = L_H L_H^T: SVD truncada de R L_H y
     V^T = (Sigma_r Vh_r) L_H^-1.  Luego quantize_lowrank_factors (método Hessiano).
  3. S con Q, L fijos y soporte J_i fijo.  Por fila: s_J = (H_d)_JJ^-1 (H_d R_i^T)_J.  Luego 4 bits como siempre.
  4. K con (s, z), L, S fijos.  ADMM-H sobre W - L - S con la grilla dada (fixed_grid, sin búsqueda de alpha).

Arranca desde la salida actual del tubo (Q de ADMM-H con búsqueda, L y S del tubo): es un punto factible, así que
el mejor estado por D nunca es peor que el del tubo + ADMM-H.  Termina con una pasada 1-3 con el K final fijo.
Los bits no cambian: mismos b, g, r y k, misma grilla (escala fp16 y cero entero por grupo).

Lo que prueba: si el error por matriz baja en todas (debe, por construcción) y la PPL en cascada no mejora, el
problema está en la métrica por capa (aditiva entre capas), no en el modelo del tubo ni en el optimizador.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

import os
import torch

from engine import quantize_lowrank_factors, quantize_sparse_unstructured


DEBUG = bool(os.environ.get("ALT_DEBUG"))


def trace(msg: str):
    """ALT_DEBUG=1: imprime el paso con la GPU sincronizada, para ubicar fallos de kernel (que no dan traceback)."""
    if DEBUG:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(f"[alt] {msg}", flush=True)


def solve_cpu64(M: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Sistemas chicos por lotes (m x k x k) en CPU y float64: el solve por lotes de hipSOLVER dio un fallo de memoria
    de GPU (sin traceback) en sistemas casi singulares (fc2 del bloque 0 de OPT-125M, ronda 2), y float64 ayuda
    justo ahí.  Mismo criterio que la eigh grande del motor."""
    out = torch.linalg.solve(M.detach().to("cpu", torch.float64), rhs.detach().to("cpu", torch.float64))
    return out.to(M.device, M.dtype)


def damped_H(eng, percdamp: float = 0.01) -> torch.Tensor:
    """La misma H amortiguada que usan get_cholesky y ADMM-Q."""
    H = eng.H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    H.diagonal().add_(percdamp * torch.mean(torch.diag(H)))
    return H


def solve_scales(K: torch.Tensor, R: torch.Tensor, Hd: torch.Tensor, groupsize: int, s0: torch.Tensor,
                 z0: torch.Tensor, maxq: int, ridge: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Paso 1.  K, R: m x n.  s0, z0: m x G (estado actual, z entero).  Devuelve s, z (m x G) y cuántas filas
    conservaron el estado anterior.
    Grilla estándar Q_ij = s_ig (K_ij - z_ig) con z entero (ADMM-Q, pairswap y la entropía de índices lo asumen).
    Dos resoluciones cerradas por fila: (a) (s, o) continuos con base [K o 1_g, 1_g]_g (2G incógnitas) para ubicar
    el cero, z = round(-o / s) en [0, maxq]; (b) s con z fijo, base [(K - z) o 1_g]_g (G incógnitas): exacto dentro de
    la familia de cero entero dado ese z.  Se regulariza hacia el estado actual y la fila se acepta solo si baja su
    D_i = e_i H_d e_i^T exacta (un minimizador exacto solo falla por mal condicionamiento numérico)."""
    m, n = K.shape
    G = -(-n // groupsize)
    grp = torch.arange(n, device=K.device) // groupsize
    onehot = torch.nn.functional.one_hot(grp, G).t().to(K.dtype)          # G x n
    eye2, eye1 = torch.eye(2 * G, device=K.device, dtype=K.dtype), torch.eye(G, device=K.device, dtype=K.dtype)

    def gram(Kc):
        """Base a_g = Kc o 1_g: M_aa, M_ae (contra 1_g) y lado derecho."""
        Kg = Kc.unsqueeze(1) * onehot.unsqueeze(0)                         # m x G x n
        KgH = Kg @ Hd                                                      # m x G x n
        M_aa = torch.einsum("mgn,mhn->mgh", KgH, Kg)
        M_ae = torch.einsum("mgn,hn->mgh", KgH, onehot)
        rhs_a = torch.einsum("mgn,mn->mg", KgH, R)
        return M_aa, M_ae, rhs_a

    def solve(M, rhs, theta0):
        lam = ridge * M.diagonal(dim1=1, dim2=2).abs().mean(1).clamp(min=1e-30)
        eye = eye2 if M.shape[1] == 2 * G else eye1
        M_reg = M + lam.view(m, 1, 1) * eye
        return solve_cpu64(M_reg, (rhs + lam.unsqueeze(1) * theta0).unsqueeze(2)).squeeze(2)

    def row_err(s_, z_):
        E = s_[:, grp] * (K - z_[:, grp]) - R
        return ((E @ Hd) * E).sum(1)

    try:
        # (a) cero continuo
        eH = onehot @ Hd
        M_aa, M_ae, rhs_a = gram(K)
        M_ee = (eH @ onehot.t()).unsqueeze(0).expand(m, G, G)
        M = torch.cat([torch.cat([M_aa, M_ae], 2), torch.cat([M_ae.transpose(1, 2), M_ee], 2)], 1)
        rhs = torch.cat([rhs_a, R @ eH.t()], 1)
        theta = solve(M, rhs, torch.cat([s0, -s0 * z0], 1))
        s_c, o_c = theta[:, :G], theta[:, G:]
        good = torch.isfinite(s_c) & torch.isfinite(o_c) & (s_c > 0)
        z = torch.where(good, torch.round(-o_c / s_c.clamp(min=1e-30)), z0).clamp(0, maxq)
        # (b) escala con z entero fijo
        M_bb, _, rhs_b = gram(K - z[:, grp])
        s = solve(M_bb, rhs_b, s0)
    except RuntimeError:
        return s0, z0, m
    ok = torch.isfinite(s).all(1) & (s > 0).all(1)
    ok &= row_err(torch.where(ok.unsqueeze(1), s, s0), torch.where(ok.unsqueeze(1), z, z0)) <= row_err(s0, z0)
    s = torch.where(ok.unsqueeze(1), s, s0)
    z = torch.where(ok.unsqueeze(1), z, z0)
    return s, z, int((~ok).sum())


def solve_lowrank(R: torch.Tensor, L_H: torch.Tensor, L_H_inv: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Paso 2 (continuo).  Devuelve U (m x r), V (n x r) con U V^T = argmin de rango r de tr((L - R) H_d (L - R)^T)."""
    u, s, vh = torch.linalg.svd(R @ L_H, full_matrices=False)
    U = u[:, :rank] * s[:rank].unsqueeze(0)
    V = (vh[:rank] @ L_H_inv).t()
    return U, V


def solve_sparse(R: torch.Tensor, Hd: torch.Tensor, mask: torch.Tensor, S0: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Paso 3 (continuo).  Valores de S sobre el soporte mask que minimizan tr((S - R) H_d (S - R)^T), por fila.
    La solución de cada fila se acepta solo si baja su D_i exacta frente a S0 (minimizador exacto: solo falla por mal
    condicionamiento numérico de (H_d)_JJ).  Devuelve S y cuántas filas conservaron S0."""
    m, n = R.shape
    S = torch.zeros_like(R)
    counts = mask.sum(1)
    kmax = int(counts.max())
    if kmax == 0:
        return S, 0
    # Índices del soporte por fila, rellenados con -1
    order = torch.argsort(mask.to(torch.int8), dim=1, descending=True, stable=True)[:, :kmax]   # m x kmax
    valid = torch.arange(kmax, device=R.device).unsqueeze(0) < counts.unsqueeze(1)             # m x kmax
    idx = torch.where(valid, order, torch.zeros_like(order))
    HJJ = Hd[idx.unsqueeze(2), idx.unsqueeze(1)]                                                # m x kmax x kmax
    eye = torch.eye(kmax, device=R.device, dtype=R.dtype)
    pad = ~(valid.unsqueeze(2) & valid.unsqueeze(1))
    HJJ = torch.where(pad, eye.unsqueeze(0).expand_as(HJJ), HJJ)
    rhs = torch.gather(R @ Hd, 1, idx) * valid                                                  # m x kmax
    vals = solve_cpu64(HJJ, rhs.unsqueeze(2)).squeeze(2)
    # Solo las posiciones válidas: el relleno apunta a la columna 0 y un scatter la pisaría con ceros
    rows = torch.arange(m, device=R.device).unsqueeze(1).expand_as(idx)
    S[rows[valid], idx[valid]] = vals[valid]

    def row_err(S_):
        E = S_ - R
        return ((E @ Hd) * E).sum(1)
    ok = torch.isfinite(S).all(1) & (row_err(S) <= row_err(S0))
    S = torch.where(ok.unsqueeze(1), S, S0)
    return S, int((~ok).sum())


# Grilla de lambda del ridge: alt_fisher_check (3346c5c) eligio 10 (el tope) o theta0 en 111/144 pasos y nunca < 0.1
LAMS = (0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0)


def ridge_fit(phi_fn, y_fn, n_tok: int, theta0: torch.Tensor, chunk: int = 2048, val_frac: float = 0.25,
              lams=LAMS) -> Tuple[torch.Tensor, float, float, float]:
    """min_theta sum_train (Phi theta - y)^2 + lam * d * ||theta - theta0||^2, d = media de la diagonal de Phi^T Phi.
    lam se elige por la pérdida en los tokens de validación (el último val_frac de la muestra, secuencias enteras);
    theta0 es candidato (lam = inf), así que la solución nunca es peor que theta0 en validación.
    Devuelve theta, lam elegido (inf si theta0), pérdida de validación de theta0 y de theta (por token)."""
    p = theta0.numel()
    dev = theta0.device
    n_train = int(round(n_tok * (1 - val_frac) / chunk)) * chunk
    A = torch.zeros(p, p, device=dev, dtype=torch.float32)
    b = torch.zeros(p, device=dev, dtype=torch.float32)
    for c0 in range(0, n_train, chunk):
        Phi, y = phi_fn(c0, min(c0 + chunk, n_train)), y_fn(c0, min(c0 + chunk, n_train))
        A += Phi.t() @ Phi
        b += Phi.t() @ y
    d = float(A.diagonal().mean().clamp(min=1e-30))
    A64, b64, t0 = A.to("cpu", torch.float64), b.to("cpu", torch.float64), theta0.reshape(-1).to("cpu", torch.float64)
    eye = torch.eye(p, dtype=torch.float64)
    cands = [t0] + [torch.linalg.solve(A64 + lam * d * eye, b64 + lam * d * t0) for lam in lams]
    Theta = torch.stack(cands, 1).to(dev, torch.float32)                     # p x C
    loss = torch.zeros(Theta.shape[1], device=dev, dtype=torch.float64)
    n_val = 0
    for c0 in range(n_train, n_tok, chunk):
        c1 = min(c0 + chunk, n_tok)
        Phi, y = phi_fn(c0, c1), y_fn(c0, c1)
        loss += (Phi @ Theta - y.unsqueeze(1)).double().pow(2).sum(0)
        n_val += c1 - c0
    best = int(loss.argmin())
    lam = float("inf") if best == 0 else lams[best - 1]
    return Theta[:, best].reshape_as(theta0), lam, float(loss[0] / n_val), float(loss[best] / n_val)


def fisher_obj(E: torch.Tensor, tok: Dict[str, torch.Tensor], chunk: int = 4096) -> float:
    """sum_t (g_t^T E x_t + A_t)^2 / T sobre toda la muestra de tokens."""
    X, G, A = tok["X"], tok["G"], tok["A"]
    tot = 0.0
    for c0 in range(0, X.shape[0], chunk):
        Xc, Gc = X[c0:c0 + chunk].float(), G[c0:c0 + chunk].float()
        a = ((Xc @ E.t()) * Gc).sum(1) + A[c0:c0 + chunk]
        tot += float(a.double().pow(2).sum())
    return tot / X.shape[0]


def kfac_stats(tok: Dict[str, torch.Tensor], chunk: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
    """A = E[g g^T] (m x m) y H = E[x x^T] (n x n) en float64 a partir de la muestra por token (kfac_check.py)."""
    X, G = tok["X"], tok["G"]
    T = X.shape[0]
    A = torch.zeros(G.shape[1], G.shape[1], device=X.device, dtype=torch.float64)
    H = torch.zeros(X.shape[1], X.shape[1], device=X.device, dtype=torch.float64)
    for c0 in range(0, T, chunk):
        Xc, Gc = X[c0:c0 + chunk].double(), G[c0:c0 + chunk].double()
        A += Gc.t() @ Gc
        H += Xc.t() @ Xc
    return A / T, H / T


def kfac_obj(E: torch.Tensor, A: torch.Tensor, H: torch.Tensor) -> float:
    """Fisher estructurada tr(A E H E^T): aproxima sum_t (g_t^T E x_t)^2 / T (kfac_check.py: 1.05x, Spearman 0.86)."""
    Ed = E.double()
    return float((A @ Ed @ H @ Ed.t()).trace())


def fisher_scales(K: torch.Tensor, z: torch.Tensor, Rfix: torch.Tensor, tok: Dict[str, torch.Tensor], groupsize: int,
                  s0: torch.Tensor) -> Tuple[torch.Tensor, float, float, float, int]:
    """Paso 1 con Fisher por token, z entero fijo.  g_t^T E x_t = sum_ig s_ig g_ti c_tig + g_t^T Rfix x_t con
    c_tig = sum_{j in g} (K - z)_ij x_tj y Rfix = L + S - W.  Ridge en s (m x G) hacia s0 (ridge_fit).
    Grupos con s <= 0 vuelven a s0."""
    m, n = K.shape
    G = s0.shape[1]
    grp = torch.arange(n, device=K.device) // groupsize
    onehot = torch.nn.functional.one_hot(grp, G).t().to(K.dtype)
    Kz_g = (K - z[:, grp]).unsqueeze(1) * onehot.unsqueeze(0)              # m x G x n
    X, Gt, A = tok["X"], tok["G"], tok["A"]

    def phi(c0, c1):
        Xc, Gc = X[c0:c1].float(), Gt[c0:c1].float()
        C = torch.einsum("tn,mgn->tmg", Xc, Kz_g)
        return (Gc.unsqueeze(2) * C).reshape(c1 - c0, m * G)

    def y(c0, c1):
        Xc, Gc = X[c0:c1].float(), Gt[c0:c1].float()
        return -(A[c0:c1] + ((Xc @ Rfix.t()) * Gc).sum(1))

    s, lam, l0, l1 = ridge_fit(phi, y, X.shape[0], s0)
    bad = ~torch.isfinite(s) | (s <= 0)
    s = torch.where(bad, s0, s)
    return s, lam, l0, l1, int(bad.sum())


def fisher_sparse(Rfix: torch.Tensor, mask: torch.Tensor, tok: Dict[str, torch.Tensor],
                  S0: torch.Tensor) -> Tuple[torch.Tensor, float, float, float]:
    """Paso 3 con Fisher por token, soporte fijo.  Phi[t, e] = g_t,i(e) x_t,j(e); Rfix = Q + L - W.  Ridge hacia S0."""
    ii, jj = mask.nonzero(as_tuple=True)
    X, Gt, A = tok["X"], tok["G"], tok["A"]

    def phi(c0, c1):
        return Gt[c0:c1].float()[:, ii] * X[c0:c1].float()[:, jj]

    def y(c0, c1):
        Xc, Gc = X[c0:c1].float(), Gt[c0:c1].float()
        return -(A[c0:c1] + ((Xc @ Rfix.t()) * Gc).sum(1))

    vals, lam, l0, l1 = ridge_fit(phi, y, X.shape[0], S0[ii, jj])
    S = torch.zeros_like(S0)
    S[ii, jj] = torch.where(torch.isfinite(vals), vals, S0[ii, jj])
    return S, lam, l0, l1


def expand_groups(s: torch.Tensor, n: int, groupsize: int) -> torch.Tensor:
    grp = torch.arange(n, device=s.device) // groupsize
    return s[:, grp]


def alternate_qls(
    eng,
    W: torch.Tensor,
    Q: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    L: torch.Tensor,
    S: torch.Tensor,
    mask: torch.Tensor,
    wbits: int,
    groupsize: int,
    rank: int,
    rounds: int = 3,
    l_bits: int = 3,
    scale_dim_l: str = "col",
    s_val_bits: int = 4,
    alpha_min: float = 0.70,
    percdamp: float = 0.01,
    update_lowrank: bool = False,
    tokens: Optional[Dict[str, torch.Tensor]] = None,
    fisher_steps: Tuple[str, ...] = ("scale", "sparse"),
) -> Dict[str, Any]:
    """Q, scale, zero: salida de run_admmq sobre W - L - S (scale y zero m x n, enteros z).  L, S, mask: del tubo.
    update_lowrank=False deja L fija (paso 2 apagado): L ajustada al residuo W - Q - S absorbe el ruido de Q, que no
    tiene estructura de rango bajo, sus factores crecen y su cuantización a l_bits cuesta más que lo que gana (medido en
    el test sintético y coherente con spectrum_diagnostic). L conserva el rol de predictor que le dio el tubo.
    tokens = {"X": T x n, "G": T x m, "A": T} (muestra por token del modelo original, A = daño acumulado de las capas
    ya comprimidas o ceros): la escala (con z del paso en H_d) y S se ajustan por ridge con la Fisher por token
    sum_t (g_t^T E x_t + A_t)^2 (fisher_scales, fisher_sparse) y el mejor estado se elige por esa cantidad.
    Devuelve el mejor estado por error funcional (eng.evaluate_functional_error con eng.W_orig = W), o por la Fisher
    por token si hay tokens.  fisher_steps dice qué pasos usan la Fisher por token (los demás quedan en H_d);
    el mejor estado se elige por la Fisher siempre que haya tokens (ablación de alt_fisher_check.py)."""
    m, n = W.shape
    maxq = 2 ** wbits - 1
    groupsize = min(groupsize, n)
    G = -(-n // groupsize)
    Hd = damped_H(eng, percdamp)
    L_H, L_H_inv = eng.get_cholesky(percdamp=percdamp)

    # Estado inicial: K, (s, o) por grupo a partir de la grilla de ADMM-H
    sc_g = scale[:, ::groupsize].clone()
    z_g = zero[:, ::groupsize].clone()
    K = torch.round(Q / scale + zero).clamp(0, maxq)
    assert (scale * (K - zero) - Q).abs().max() <= 1e-3 * scale.abs().max(), "Q no está en su grilla"
    s, z = sc_g, z_g
    assert (z == z.round()).all(), "el cero de ADMM-H debe ser entero"

    def assemble(s_, z_, K_, L_, S_):
        return expand_groups(s_, n, groupsize) * (K_ - expand_groups(z_, n, groupsize)) + L_ + S_

    def err(Wa):
        return eng.evaluate_functional_error(Wa)

    if tokens is not None:
        tok = {k: v.to(W.device) for k, v in tokens.items()}

    def obj(Wa):
        """Cantidad que decide el mejor estado: D, o la Fisher por token si hay tokens."""
        return fisher_obj(Wa - W, tok) if tokens is not None else err(Wa)

    lams: List[float] = []
    best = {"err": obj(Q + L + S), "s": s, "z": z, "K": K, "L": L, "S": S, "step": "init"}
    history: List[Dict[str, float]] = [{"step": "init", "err": best["err"], "D": err(Q + L + S)}]
    n_bad_total = 0

    def continuous_steps(s_, z_, K_, L_, S_, final: bool):
        """Pasos 1-3 con K fijo.  Dentro de una ronda L y S nuevas se aceptan siempre: el K actual ya absorbió el
        error de cuantización de las viejas y el paso K siguiente absorbe el de las nuevas, así que compararlas con
        este K sería sesgado.  En la pasada final (K fijo, sin paso K después) se aceptan solo si bajan D."""
        nonlocal n_bad_total
        # 1. escala y cero
        trace("scale: inicio")
        s_, z_, n_bad = solve_scales(K_, W - L_ - S_, Hd, groupsize, s_, z_, maxq)
        n_bad_total += n_bad
        if tokens is not None and "scale" in fisher_steps:
            s_, lam, l0, l1, n_bad = fisher_scales(K_, z_, L_ + S_ - W, tok, groupsize, s_)
            n_bad_total += n_bad
            lams.append(lam)
            history.append({"step": "scale_fisher_val", "val0": l0, "val1": l1, "lam": lam})
        history.append({"step": "scale", "err": obj(assemble(s_, z_, K_, L_, S_))})
        Qc = expand_groups(s_, n, groupsize) * (K_ - expand_groups(z_, n, groupsize))
        trace(f"scale: fin, filas rechazadas {n_bad}")
        # 2. L
        if rank > 0 and update_lowrank:
            U, V = solve_lowrank(W - Qc - S_, L_H, L_H_inv, rank)
            if l_bits >= 16:
                L_new = U @ V.t()
            else:
                U_q, V_q = quantize_lowrank_factors(U, V, eng.H, l_bits, scale_dim=scale_dim_l, method="hessian")
                L_new = U_q @ V_q.t()
            e_new, e_old = obj(Qc + L_new + S_), obj(Qc + L_ + S_)
            acc = (e_new < e_old) if final else True
            if acc:
                L_ = L_new
            history.append({"step": "lowrank", "err": e_new if acc else e_old, "accepted": float(acc)})
        # 3. S
        if mask.any():
            trace("sparse: inicio")
            if tokens is not None and "sparse" in fisher_steps:
                S_new, lam, l0, l1 = fisher_sparse(Qc + L_ - W, mask, tok, S_)
                lams.append(lam)
                history.append({"step": "sparse_fisher_val", "val0": l0, "val1": l1, "lam": lam})
            else:
                S_new, n_bad = solve_sparse(W - Qc - L_, Hd, mask, S_)
                n_bad_total += n_bad
            trace("sparse: resuelto")
            if s_val_bits < 16:
                S_new = quantize_sparse_unstructured(S_new, mask, eng.H, s_val_bits)
            e_new, e_old = obj(Qc + L_ + S_new), obj(Qc + L_ + S_)
            acc = (e_new < e_old) if final else True
            if acc:
                S_ = S_new
            history.append({"step": "sparse", "err": e_new if acc else e_old, "accepted": float(acc)})
        return s_, z_, L_, S_

    def consider(s_, z_, K_, L_, S_, tag: str):
        Wa = assemble(s_, z_, K_, L_, S_)
        e = obj(Wa)
        history.append({"step": tag, "err": e, "D": err(Wa)})
        if e < best["err"]:
            best.update(err=e, s=s_, z=z_, K=K_, L=L_, S=S_, step=tag)

    for rd in range(rounds):
        s, z, L, S = continuous_steps(s, z, K, L, S, final=False)
        consider(s, z, K, L, S, f"round{rd}_continuous")
        # 4. K con la grilla dada
        eng.W_orig = W - L - S
        trace(f"K: inicio ronda {rd}, s en [{float(s.min()):.3e}, {float(s.max()):.3e}], z en [{float(z.min()):.0f}, {float(z.max()):.0f}]")
        try:
            res = eng.run_admmq(wbits=wbits, groupsize=groupsize, alpha_min=alpha_min, scale="hessian",
                                fixed_grid=(s, z))
        finally:
            eng.W_orig = W
        trace(f"K: ADMM terminado ronda {rd}")
        sc_full, zr_full = res["Q_scale"].to(W), res["Q_zero_grid"].to(W)
        K_new = torch.round(res["W_approx"] / sc_full + zr_full).clamp(0, maxq)
        assert (sc_full * (K_new - zr_full) - res["W_approx"]).abs().max() <= 1e-3 * sc_full.abs().max()
        s, z = sc_full[:, ::groupsize], zr_full[:, ::groupsize]
        K = K_new
        consider(s, z, K, L, S, f"round{rd}_K")
    # Pasada final con K fijo
    s, z, L, S = continuous_steps(s, z, K, L, S, final=True)
    consider(s, z, K, L, S, "final_continuous")

    s, z, K, L, S = best["s"], best["z"], best["K"], best["L"], best["S"]
    sc_full, z_full = expand_groups(s, n, groupsize), expand_groups(z, n, groupsize)
    Q_best = sc_full * (K - z_full)
    return {
        "W_approx": Q_best + L + S,
        "Q": Q_best, "L": L, "S": S,
        "Q_idx": K - z_full, "Q_zero": z_full, "Q_scale": sc_full,
        "functional_error": err(Q_best + L + S),
        "alt_history": history,
        "alt_init_err": history[0]["D"],
        **({"alt_fisher_init": history[0]["err"], "alt_fisher": best["err"], "alt_lams": lams}
           if tokens is not None else {}),
        "alt_bad_rows": n_bad_total,
        "alt_best_step": best["step"],
    }
