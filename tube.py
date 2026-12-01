#!/usr/bin/env python3
"""
Descomposición Q + L + S por tubo: L y S no aproximan W, preparan el residuo para Q.

Con T = W - L - S, intervalo [lo, hi] por fila y grupo, y pesos p_j = r_jj^2 (pivotes
de GPTQ: H^{-1} = U^T U, r_jj = 1 / U_jj), el error de cuantizar T se modela como

    D = sum_{i,g} [ A_g (hi - lo)^2 / (12 (2^b - 1)^2)
                    + sum_{j in g} p_j ((T_ij - hi)_+^2 + (lo - T_ij)_+^2) ]

con A_g = sum_{j in g} p_j. Las entradas dentro del tubo no pagan nada extra.

    min_{U, V, S, lo, hi}  D + lambda ||S||_0

S se elige por exceso ponderado p_j * exceso^2 y U, V, lo, hi por descenso de gradiente.
El presupuesto de S se fija con `sparsity`, que equivale a fijar lambda. Al final se
cuantizan L y S, y GPTQ corre último sobre W - L - S: su error absorbe el de los otros dos.
"""
from __future__ import annotations
import determinism  # noqa: F401  (modo determinista antes de usar la GPU)
import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from engine import lowrank_bits, quantize_lowrank_factors, quantize_sparse_unstructured, sparse_bits


def group_extremes(T: torch.Tensor, g: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mínimo y máximo por fila y grupo, incluyendo siempre el cero."""
    lo, hi = [], []
    for start in range(0, T.shape[1], g):
        part = T[:, start:start + g]
        lo.append(part.min(1).values.clamp(max=0))
        hi.append(part.max(1).values.clamp(min=0))
    return torch.stack(lo, 1), torch.stack(hi, 1)


def excess(T: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, grp: torch.Tensor) -> torch.Tensor:
    """Distancia de cada entrada al tubo (cero adentro)."""
    return (T - hi[:, grp]).clamp(min=0) + (lo[:, grp] - T).clamp(min=0)


def select_sparse(T, lo, hi, grp, p, k: int) -> torch.Tensor:
    """Máscara con las k entradas de mayor exceso ponderado. Puede quedar con menos."""
    if k <= 0:
        return torch.zeros_like(T, dtype=torch.bool)
    score = (p.unsqueeze(0) if p.dim() == 1 else p) * excess(T, lo, hi, grp).pow(2)
    thresh = torch.topk(score.flatten(), k).values[-1]
    return (score >= thresh) & (score > 0)


def tube_loss(T, lo, hi, grp, p, A, width_coef, mask=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Devuelve (costo del ancho, costo de lo que se sale), ambos por fila."""
    m = T.shape[0]
    width = (width_coef * A.unsqueeze(0) * (hi - lo).pow(2)).sum() / m
    out = p.unsqueeze(0) * excess(T, lo, hi, grp).pow(2)
    if mask is not None:
        out = out.masked_fill(mask, 0.0)
    return width, out.sum() / m


def clip_error(T, lo, hi, grp) -> torch.Tensor:
    """clip(T) - T: cero adentro del tubo, hacia el borde afuera (con signo)."""
    return (hi[:, grp] - T).clamp(max=0) + (lo[:, grp] - T).clamp(min=0)


def fisher_tube_loss(T, lo, hi, grp, Agrp, width_coef, X, G, mask=None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Valor esperado de la Fisher por token bajo el modelo del tubo (en unidades normalizadas por sigma^2):
    redondeo  sum_{i,g} A_ig (hi - lo)^2 / (12 (2^b - 1)^2),  A_ig = sum_{j en g} M_ij,  M_ij = E_t[g_ti^2 x_tj^2]
    recorte   E_t[(g_t^T C x_t)^2],  C = clip(T) - T  (cero en las entradas de S), sobre la muestra de tokens X, G."""
    width = (width_coef * Agrp * (hi - lo).pow(2)).sum()
    C = clip_error(T, lo, hi, grp)
    if mask is not None:
        C = C.masked_fill(mask, 0.0)
    a = ((G @ C) * X).sum(1)
    return width, a.pow(2).mean()


def tube_compress(
    eng,
    wbits: int = 3,
    rank: int = 16,
    sparsity: float = 0.005,
    groupsize: int = 64,
    l_bits: int = 3,
    s_val_bits: int = 8,
    s_index: str = "rowcount",
    scale_dim_l: str = "col",
    rounds: int = 3,
    steps: int = 150,
    lr: float = 3e-3,
    alpha_min: float = 0.40,
    init: str = "hessian",
    quantizer: str = "gptq",
    grid: str = "search",
    compare_grids: Tuple[str, ...] = (),
    return_grid_W: bool = False,
    fisher: Optional[Dict[str, torch.Tensor]] = None,
    return_internals: bool = False,
    cross: Optional[Dict[str, Any]] = None,
    alt_rounds: int = 0,
    alt_lowrank: bool = False,
    alt_tokens: Optional[Dict[str, torch.Tensor]] = None,
    alt_fisher_steps: Tuple[str, ...] = ("scale", "sparse"),
    joint: str = "",
    joint_variants: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """grid elige el intervalo inicial de Q (solo con quantizer="admm*"):
      "search"     búsqueda de alpha de ADMM-H, como siempre (lo y hi del tubo se descartan);
      "tube"       el lo, hi que optimizó el tubo junto con L;
      "tube_refit" lo, hi reoptimizados con el modelo del tubo sobre el target final (L ya cuantizada);
      "tube_refit_z" el ancho de "tube_refit", con el cero entero que minimiza el modelo del tubo
                   (el 0 tiene que ser un nivel de la grilla: lo = -z s, hi = (2^b - 1 - z) s).
    compare_grids cuantiza el mismo target con otras opciones y devuelve sus errores en "grid_errors".
    fisher = {"M": m x n, "X": T_s x n, "G": T_s x m} cambia el objetivo del tubo por el valor esperado de la Fisher
    por token (fisher_tube_loss): M_ij = E_t[g_ti^2 x_tj^2] sobre la calibración, X y G una muestra de tokens
    (entradas de la capa y gradiente de la pérdida respecto de su salida). Afecta L, S, el intervalo y su recálculo.
    alt_rounds > 0 (solo con quantizer="admm*"): después del tubo y de ADMM-H, alternancia exacta en D con el
    cuantizador adentro (alternate.alternate_qls): escala y cero, L, S por mínimos cuadrados en H y K por ADMM-H con
    la grilla dada, partiendo del resultado del tubo. Nunca empeora el error funcional por matriz.
    alt_tokens = {"X", "G", "A"} (pipeline, alt_fisher): la escala y S se ajustan con la Fisher por token
    sum_t (g_t^T E x_t + A_t)^2 en vez de D, y el mejor estado se elige por esa cantidad.
    joint = "hw" o "kfac" (solo con quantizer="admm*"): después del tubo y de ADMM-H, ADMM conjunto de Q, L y S
    (joint_admm.py) con la vara H_w o la de Kronecker (esta necesita alt_tokens). Arranca del resultado del tubo
    y nunca empeora por matriz en su vara.
    joint_variants (diagnóstico, joint_diag.py): lista de {"name", **kwargs de joint_admm}; corre cada variante sobre
    el mismo punto de partida, guarda su resumen en diagnostics["joint_variants"] y se queda con la primera."""
    W = eng.W_orig.clone().float()
    m, n = eng.rows, eng.columns
    dev = W.device

    L_H, L_H_inv = eng.get_cholesky()
    U_h = torch.linalg.cholesky(torch.cholesky_inverse(L_H), upper=True)
    p = torch.diag(U_h).pow(-2)
    p_mean = p.mean()
    p = p / p_mean
    grp = torch.arange(n, device=dev) // groupsize
    A = torch.zeros(int(grp.max()) + 1, device=dev).index_add(0, grp, p)
    width_coef = 1.0 / (12 * (2 ** wbits - 1) ** 2)

    sigma = W.std().clamp(min=1e-12)
    Wn = W / sigma

    U, V = None, None
    if rank > 0:
        if init == "hessian":
            u, s, vh = torch.linalg.svd(Wn @ L_H, full_matrices=False)
            V = vh[:rank].t().mT @ L_H_inv
            V = V.t()
        elif init == "pivot":
            r_diag = p.sqrt()
            u, s, vh = torch.linalg.svd(Wn * r_diag.unsqueeze(0), full_matrices=False)
            V = (vh[:rank] / r_diag.unsqueeze(0)).t()
        else:
            raise ValueError(f"init desconocido: {init}")
        U = u[:, :rank] * s[:rank].unsqueeze(0)
        # Equilibrar factores para que un único lr sirva a ambos
        gamma = (V.norm(dim=0) / U.norm(dim=0).clamp(min=1e-12)).sqrt()
        U, V = U * gamma.unsqueeze(0), V / gamma.unsqueeze(0)

    def residual(u_mat, v_mat):
        return Wn if u_mat is None else Wn - u_mat @ v_mat.t()

    T = residual(U, V)
    lo, hi = group_extremes(T, groupsize)
    lo, hi = 0.85 * lo, 0.85 * hi
    k = int(sparsity * m * n)

    if fisher is not None:
        Mf = fisher["M"].to(dev).float()
        Xf, Gf = fisher["X"].to(dev).float(), fisher["G"].to(dev).float()
        # Escala: M / c y G / sqrt(c), con c = media(M), y todo dividido por m (como tube_loss). Los dos términos
        # escalan igual, así que el mínimo no cambia; solo evita gradientes diminutos frente al eps de Adam.
        c_f = Mf.mean().clamp(min=1e-30)
        fisher_scale = float(c_f) * m
        Mf, Gf = Mf / c_f, Gf / c_f.sqrt()
        Agrp = torch.zeros(m, int(grp.max()) + 1, device=dev).index_add(1, grp, Mf)
        sel_w = Mf

        def loss_fn(T_, lo_, hi_, mask_=None):
            w_, o_ = fisher_tube_loss(T_, lo_, hi_, grp, Agrp, width_coef, Xf, Gf, mask_)
            return w_ / m, o_ / m
    else:
        sel_w = p

        def loss_fn(T_, lo_, hi_, mask_=None):
            return tube_loss(T_, lo_, hi_, grp, p, A, width_coef, mask_)
    if cross is not None:
        # Término entre capas (paso 6 de la derivación): 2 <E, B>, B = E_t[A_t g_t x_t^T], A_t = daño acumulado de las
        # capas ya comprimidas. En el tubo E = sigma * clip_error (el redondeo tiene media cero y no aporta).
        # Unidades: el cuadrático del tubo por kappa da la Fisher por token con la aproximación escalar
        # (1/m) E_t[||g||^2 ||E x||^2]; kappa = sigma^2 p_mean E_t||g||^2 / (2 seqlen), porque la H del motor es
        # 2 seqlen E_t[w x x^T] con pesos w = ||g||^2 / media. Sin inversiones: no tiene el problema de escala de E*.
        Bn = cross["B"].to(dev).float()
        kappa = float(sigma ** 2 * p_mean) * float(cross["s_g"]) / (2 * float(cross["seqlen"]))
        lin_coef = 2 * float(sigma) / max(kappa, 1e-30)
        base_loss = loss_fn

        def loss_fn(T_, lo_, hi_, mask_=None):
            w_, o_ = base_loss(T_, lo_, hi_, mask_)
            C = clip_error(T_, lo_, hi_, grp)
            if mask_ is not None:
                C = C.masked_fill(mask_, 0.0)
            return w_, o_ + lin_coef * (C * Bn).sum()
    mask = select_sparse(T, lo, hi, grp, sel_w, k)

    width0, out0 = loss_fn(T, lo, hi)
    history: List[float] = [(width0 + out0).item()]

    params = [lo.requires_grad_(), hi.requires_grad_()]
    if U is not None:
        params += [U.requires_grad_(), V.requires_grad_()]

    with torch.enable_grad():
        for _ in range(rounds):
            opt = torch.optim.Adam(params, lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            for _ in range(steps):
                opt.zero_grad()
                T = residual(U, V)
                width, out = loss_fn(T, lo, hi, mask)
                (width + out).backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    lo.clamp_(max=0)
                    hi.clamp_(min=0)
            with torch.no_grad():
                T = residual(U, V)
                mask = select_sparse(T, lo, hi, grp, sel_w, k)
                width, out = loss_fn(T, lo, hi, mask)
                history.append((width + out).item())

    with torch.no_grad():
        lo, hi = lo.detach(), hi.detach()
        L = torch.zeros_like(W)
        if U is not None:
            root = sigma.sqrt()
            U_c, V_c = U.detach() * root, V.detach() * root
            if l_bits >= 16:
                L = U_c @ V_c.t()
            else:
                U_q, V_q = quantize_lowrank_factors(U_c, V_c, eng.H, l_bits, scale_dim=scale_dim_l,
                                                    method="hessian")
                L = U_q @ V_q.t()

        # S se decide después de cuantizar L, para que vea el residuo real
        S = torch.zeros_like(W)
        if k > 0:
            T = (W - L) / sigma
            mask = select_sparse(T, lo, hi, grp, sel_w, k)
            S[mask] = (W - L)[mask]
            if s_val_bits < 16:
                S = quantize_sparse_unstructured(S, mask, eng.H, s_val_bits)

        target = W - L - S
        rng0 = group_extremes(W, groupsize)
        rng1 = group_extremes(target, groupsize)
        range_ratio = ((rng1[1] - rng1[0]).mean() / (rng0[1] - rng0[0]).mean()).item()

        # Modelo del tubo sobre el target final, en unidades de error funcional (por fila).
        Tn = target / sigma
        to_func = float(sigma ** 2 * p_mean)

        def refit(lo0, hi0, iters: int = 300):
            lo_r, hi_r = lo0.clone().requires_grad_(), hi0.clone().requires_grad_()
            opt_r = torch.optim.Adam([lo_r, hi_r], lr=lr)
            with torch.enable_grad():
                for _ in range(iters):
                    opt_r.zero_grad()
                    w_r, o_r = loss_fn(Tn, lo_r, hi_r)
                    (w_r + o_r).backward()
                    opt_r.step()
                    with torch.no_grad():
                        lo_r.clamp_(max=0)
                        hi_r.clamp_(min=0)
            return lo_r.detach(), hi_r.detach()

        intervals = {"tube": (lo, hi)}
        if grid == "tube_refit" or "tube_refit" in compare_grids:
            intervals["tube_refit"] = refit(lo, hi)
        if grid == "tube_refit_z" or "tube_refit_z" in compare_grids:
            lo_r, hi_r = intervals.get("tube_refit") or refit(lo, hi)
            maxq = 2 ** wbits - 1
            step = (hi_r - lo_r).clamp(min=1e-12) / maxq
            best_cost, best_z = None, None
            for z in range(maxq + 1):
                exc = excess(Tn, -z * step, (maxq - z) * step, grp).pow(2) * p.unsqueeze(0)
                cost = torch.zeros_like(step).index_add(1, grp, exc)
                if best_cost is None:
                    best_cost, best_z = cost, torch.zeros_like(step)
                else:
                    upd = cost < best_cost
                    best_cost, best_z = torch.where(upd, cost, best_cost), torch.where(upd, float(z), best_z)
            intervals["tube_refit_z"] = (-best_z * step, (maxq - best_z) * step)
        model_pred = {}
        for name, (l_, h_) in intervals.items():
            w_, o_ = loss_fn(Tn, l_, h_)
            model_pred[name] = float(w_ + o_) * (float(sigma ** 2) * fisher_scale if fisher is not None else to_func)

        def quantize_target(g: str):
            eng.W_orig = target
            try:
                if quantizer.startswith("admm"):
                    fi = None if g == "search" else (intervals[g][0] * sigma, intervals[g][1] * sigma)
                    return eng.run_admmq(wbits=wbits, groupsize=groupsize, alpha_min=alpha_min,
                                         scale="hessian" if quantizer == "admm_h" else "admm", fixed_interval=fi)
                if g != "search":
                    raise ValueError("grid distinto de 'search' solo está implementado para ADMM-Q")
                return eng.run_triad_quant_only(wbits=wbits, groupsize=groupsize, alpha_min=alpha_min)
            finally:
                eng.W_orig = W

        res = quantize_target(grid)
        maxq_g = 2 ** wbits - 1
        w_abs = W.abs().flatten()
        w_rank = torch.empty_like(w_abs)
        w_rank[w_abs.argsort()] = torch.arange(w_abs.numel(), device=dev, dtype=w_abs.dtype) / w_abs.numel()
        w_rank = w_rank.view_as(W)
        row_sd = target.std(1, keepdim=True).clamp(min=1e-12)

        def clip_stats(r_: Dict[str, Any]) -> Dict[str, float]:
            """Entradas de target fuera del intervalo final de Q por más de medio escalón (recortadas)."""
            sc, zr = r_.get("Q_scale"), r_.get("Q_zero_grid")
            if sc is None:
                return {}
            sc, zr = sc.to(target), zr.to(target)
            lo_f, hi_f = -zr * sc, (maxq_g - zr) * sc
            out_ = (target - hi_f).clamp(min=0) + (lo_f - target).clamp(min=0)
            clip = out_ > 0.5 * sc
            e2 = (target - r_["W_approx"]).pow(2) * torch.diag(eng.H).unsqueeze(0)
            n_c = int(clip.sum())
            return {"frac_clipped": n_c / clip.numel(),
                    "clip_share_diagH_err": float(e2[clip].sum() / e2.sum().clamp(min=1e-30)),
                    "clipped_mean_abs_z": float((target.abs() / row_sd)[clip].mean()) if n_c else 0.0,
                    "clipped_mean_W_rank": float(w_rank[clip].mean()) if n_c else 0.0,
                    "frac_clipped_in_top1pct_W": float((w_rank[clip] >= 0.99).double().mean()) if n_c else 0.0,
                    "mean_width_over_range": float(((hi_f - lo_f) / (target.amax(1, keepdim=True)
                                                                      - target.amin(1, keepdim=True))).mean())}

        HW = W @ eng.H
        wHw = float((HW * W).sum())

        def align_stats(Wa: torch.Tensor) -> Dict[str, float]:
            """Alineación del error E = Wa - W con W en la métrica de H (espacio de salidas).
            cos_H < 0: el error apunta contra W (encoge la salida). gain_H = <Wa, W>_H / <W, W>_H: ganancia
            media de la salida en la dirección de W (1 = sin encogimiento)."""
            E = Wa - W
            eHw = float((HW * E).sum())
            eHe = float(((E @ eng.H) * E).sum())
            return {"cos_H": eHw / max((eHe * wHw) ** 0.5, 1e-30), "gain_H": 1.0 + eHw / max(wHw, 1e-30),
                    "cos_frob": float((E * W).sum() / (E.norm() * W.norm()).clamp(min=1e-30))}

        grid_errors = {grid: eng.evaluate_functional_error(res["W_approx"] + L + S)}
        grid_clip = {grid: {**clip_stats(res), **align_stats(res["W_approx"] + L + S)}}
        grid_W = {grid: res["W_approx"] + L + S} if return_grid_W else {}
        for g in compare_grids:
            if g not in grid_errors:
                r_g = quantize_target(g)
                grid_errors[g] = eng.evaluate_functional_error(r_g["W_approx"] + L + S)
                grid_clip[g] = {**clip_stats(r_g), **align_stats(r_g["W_approx"] + L + S)}
                if return_grid_W:
                    grid_W[g] = r_g["W_approx"] + L + S
        W_approx = res["W_approx"] + L + S
        err = eng.evaluate_functional_error(W_approx)
        alt = None
        if alt_rounds > 0:
            if not quantizer.startswith("admm") or res.get("Q_scale") is None:
                raise ValueError("alt_rounds requiere quantizer='admm*' con grilla recuperable")
            from alternate import alternate_qls
            alt = alternate_qls(eng, W, res["W_approx"], res["Q_scale"].to(W), res["Q_zero_grid"].to(W), L, S,
                                mask if k > 0 else torch.zeros_like(W, dtype=torch.bool), wbits=wbits,
                                groupsize=groupsize, rank=rank, rounds=alt_rounds, l_bits=l_bits,
                                scale_dim_l=scale_dim_l, s_val_bits=s_val_bits, alpha_min=alpha_min,
                                update_lowrank=alt_lowrank, tokens=alt_tokens, fisher_steps=alt_fisher_steps)
            W_approx, S = alt["W_approx"], alt["S"]
            err = eng.evaluate_functional_error(W_approx)
            grid_errors[grid + "_alt"] = err

        jnt = None
        if joint:
            if alt is not None or not quantizer.startswith("admm") or res.get("Q_scale") is None:
                raise ValueError("joint requiere quantizer='admm*' con grilla recuperable y sin alt_rounds")
            from joint_admm import joint_admm
            jv_out = []
            for jv in (joint_variants or [{"name": "default"}]):
                kw_ = {kk: v for kk, v in jv.items() if kk != "name"}
                j_ = joint_admm(eng, W, res["W_approx"], res["Q_scale"].to(W), res["Q_zero_grid"].to(W), L, S, k,
                                wbits=wbits, groupsize=groupsize, rank=rank, l_bits=l_bits, scale_dim_l=scale_dim_l,
                                s_val_bits=s_val_bits, vara=joint, tokens=alt_tokens, **kw_)
                if jnt is None:
                    jnt = j_
                jv_out.append({"name": jv["name"], **{kk: j_[kk] for kk in (
                    "joint_f_init", "joint_f", "joint_phase_f", "joint_best_stage", "joint_best_it", "joint_refreshed",
                    "joint_cond", "joint_pairswap", "joint_support_kept", "joint_history")}})
                del j_
            W_approx, S = jnt["W_approx"], jnt["S"]
            err = eng.evaluate_functional_error(W_approx)
            grid_errors[grid + "_joint"] = err

        bits_l = lowrank_bits(m, n, rank, l_bits, scale_dim_l) / (m * n)
        sb = sparse_bits(m, n, S, "unstructured", s_val_bits, s_index, 0)
        bits = wbits + 32.0 / groupsize + bits_l + sb["total"] / (m * n)

    return {
        "functional_error": err,
        "bits": float(bits),
        "effective_bits": float(bits),
        "effective_bits_csr": float(bits),
        "bits_L": bits_l,
        "bits_S": sb["total"] / (m * n),
        "k_sparse": sb["k"],
        "range_ratio": range_ratio,
        "model_history": history,
        "grid_errors": grid_errors,
        "grid_clip": grid_clip,
        "grid_W": grid_W,
        "model_pred": model_pred,
        # Diagnóstico: target final de Q e intervalos del tubo (en unidades de W).
        "internals": ({"target": target, "intervals": {k: (l_ * sigma, h_ * sigma) for k, (l_, h_) in intervals.items()}}
                      if return_internals else None),
        "W_approx": W_approx,
        "L_q": L,  # 11-30: L y S finales (cuantizadas), para usarlas fuera del tubo
        "S_q": S,
        "Q_idx": alt["Q_idx"] if alt else (jnt["Q_idx"] if jnt else res.get("Q_idx")),
        "Q_zero": alt["Q_zero"] if alt else (jnt["Q_zero"] if jnt else res.get("Q_zero")),
        "diagnostics": ({"alt_init_err": alt["alt_init_err"], "alt_err": alt["functional_error"],
                         **{k: alt[k] for k in ("alt_fisher_init", "alt_fisher", "alt_lams") if k in alt},
                         "alt_best_step": alt["alt_best_step"], "alt_bad_rows": alt["alt_bad_rows"],
                         "alt_history": alt["alt_history"]} if alt else
                        {"joint_err_init": grid_errors[grid], **{k_: jnt[k_] for k_ in (
                            "joint_f_init", "joint_f", "joint_best_it", "joint_best_stage", "joint_refreshed",
                            "joint_support_kept", "joint_fisher_init", "joint_fisher") if k_ in jnt},
                         **({"joint_variants": jv_out} if joint_variants else {})} if jnt else {}),
        "groupsize": groupsize,
        "wbits": wbits,
    }
