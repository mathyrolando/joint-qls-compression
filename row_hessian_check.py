#!/usr/bin/env python3
"""
¿Se puede estimar una Hessiana por fila de salida, H_i = E_t[g_ti^2 x_t x_t^T], y sirve para cuantizar?

Prueba previa al cuantizador "GPTQ por fila" (objetivo roww = sum_i e_i^T H_i e_i). Para 7 matrices de OPT-125M
(las de tube_fisher_oos.py --rtn), con X y G del modelo original (etiquetas muestreadas) en 64 secuencias:
  mitad A = secuencias 0-31 (para cuantizar), mitad B = 32-63 (para evaluar).
Sobre una muestra de filas, cuantiza con GPTQ (grilla min-max por grupo, bits K-FAC del presupuesto 3.0) usando
como Hessiana:
  shared   H = E[x x^T] (GPTQ actual; equivale a K-FAC con G diagonal)
  tokw     E[(sum_i g_ti^2) x x^T]          (peso escalar por token)
  head     E[(sum_{i en cabeza} g_ti^2) x x^T]   (solo q/k/v; 12 grupos de 64 filas)
  kmeans   16 grupos de filas por perfil de g_ti^2
  row      H_i de la mitad A               (roww exacto)
  oracle   H_i de la mitad B               (cota optimista: cuantiza con la medida de evaluación)
y evalúa cada resultado con e_i^T H_i^B e_i (sumado sobre filas, relativo a RTN). Con dos amortiguamientos.
También mide estabilidad de los pivotes p_ij = 1/U_jj^2 entre mitades frente a su variación entre filas.

Uso (desde la raíz del repositorio, en CPU):
    CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= python -u row_hessian_check.py
"""
from __future__ import annotations
import json
from pathlib import Path

import torch

import pipeline  # noqa: F401  (rutas de common/)
from data_loader import get_wikitext2, set_seed
from token_weights import collect_fisher_data
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "row_hessian_check.json"
SEED, BUDGET, GS, NSEQ = 42, 3.0, 256, 64
KEYS = [(2, "self_attn.v_proj"), (4, "self_attn.v_proj"), (6, "self_attn.v_proj"), (9, "self_attn.v_proj"),
        (11, "self_attn.k_proj"), (5, "fc1"), (5, "fc2")]
DAMPS = (0.01, 0.1)
N_ROWS = {"fc2": 24}
N_ROWS_DEFAULT = 96
K_MEANS = 16


def gram(X, w, chunk=16384):
    """sum_t w_t x_t x_t^T / T, X (T x n) half, w (T,) o None."""
    n = X.shape[1]
    H = torch.zeros(n, n, dtype=torch.float64)
    for s in range(0, X.shape[0], chunk):
        x = X[s:s + chunk].float()
        xw = x if w is None else x * w[s:s + chunk, None].float()
        H += (xw.t() @ x).double()
    return (H / X.shape[0]).float()


def grid_minmax(w, bits):
    maxq = 2 ** bits - 1
    wg = w.view(-1, GS)
    lo, hi = wg.amin(1).clamp(max=0), wg.amax(1).clamp(min=0)
    sc = ((hi - lo) / maxq).clamp(min=1e-12)
    z = torch.round(-lo / sc)
    return sc.repeat_interleave(GS), z.repeat_interleave(GS), maxq


def quant(x, sc, z, maxq):
    return (torch.clamp(torch.round(x / sc) + z, 0, maxq) - z) * sc


def chol_upper_inv(H, damp):
    H = H.double().clone()
    dead = torch.diag(H) <= 0
    H[dead, dead] = 1.0
    H += damp * torch.diag(H).mean() * torch.eye(H.shape[0], dtype=H.dtype)
    Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    return torch.linalg.cholesky(Hinv, upper=True).float()


def gptq_row(w, U, sc, z, maxq):
    w = w.clone()
    q = torch.empty_like(w)
    for j in range(w.numel()):
        q[j] = quant(w[j:j + 1], sc[j:j + 1], z[j:j + 1], maxq)
        err = (w[j] - q[j]) / U[j, j]
        w[j + 1:] -= err * U[j, j + 1:]
    return q


def kmeans_rows(P, k, iters=30, seed=0):
    """P (r x d) perfiles no negativos; k-means con distancia coseno."""
    Pn = P / P.norm(dim=1, keepdim=True).clamp(min=1e-12)
    g = torch.Generator().manual_seed(seed)
    C = Pn[torch.randperm(P.shape[0], generator=g)[:k]].clone()
    for _ in range(iters):
        lab = (Pn @ C.t()).argmax(1)
        for c in range(k):
            if (lab == c).any():
                C[c] = Pn[lab == c].mean(0)
                C[c] /= C[c].norm().clamp(min=1e-12)
    return lab


@torch.no_grad()
def main():
    set_seed(SEED)
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    from pipeline import get_opt, find_sublayers
    ref = get_opt("facebook/opt-125m")
    W0 = {k: dict(find_sublayers(ref.model.decoder.layers[k[0]]))[k[1]].weight.data.float().clone() for k in KEYS}
    del ref
    with torch.enable_grad():
        fd = collect_fisher_data(dataloader, torch.device("cpu"), n_m=NSEQ, n_sample=NSEQ, seed=SEED + 2,
                                 keys=set(KEYS))
    print("X y G juntados", flush=True)

    rows_out = []
    for key in KEYS:
        li, name = key
        X, G = fd[key]["X"], fd[key]["G"]
        T = X.shape[0]
        A, B = slice(0, T // 2), slice(T // 2, T)
        W = W0[key]
        m, n = W.shape
        bits = bit_map[f"{li}.{name}"]
        short = name.split(".")[-1]
        nr = N_ROWS.get(short, N_ROWS_DEFAULT)
        rows = torch.arange(0, m, m // nr)[:nr]
        G2A, G2B = G[A].float().pow(2), G[B].float().pow(2)

        hess = {"shared": {}, "tokw": {}}
        H_shared = gram(X[A], None)
        H_tokw = gram(X[A], G2A.sum(1))
        groups = {}
        if short in ("q_proj", "k_proj", "v_proj"):
            groups["head"] = torch.arange(m) // 64
        sub = torch.randperm(G2A.shape[0], generator=torch.Generator().manual_seed(0))[:8192]
        groups["kmeans"] = kmeans_rows(G2A[sub].t().contiguous(), K_MEANS)
        H_group = {gname: {int(c): gram(X[A], G2A[:, lab == c].sum(1)) for c in lab[rows].unique()}
                   for gname, lab in groups.items()}
        H_rowA = {int(i): gram(X[A], G2A[:, i]) for i in rows}
        H_rowB = {int(i): gram(X[B], G2B[:, i]) for i in rows}
        print(key, "hessianas armadas", flush=True)

        rec = {"layer": li, "matrix": name, "wbits": bits, "n_rows": len(rows), "tokens_per_half": T // 2}
        # Estabilidad de pivotes: variación entre mitades vs entre filas (log de pivotes normalizados por fila)
        for damp in DAMPS:
            la, lb = [], []
            for i in rows:
                pa = 1 / torch.diag(chol_upper_inv(H_rowA[int(i)], damp)).pow(2)
                pb = 1 / torch.diag(chol_upper_inv(H_rowB[int(i)], damp)).pow(2)
                la.append((pa / pa.mean()).log())
                lb.append((pb / pb.mean()).log())
            la, lb = torch.stack(la), torch.stack(lb)
            rec[f"pivot_logdiff_halves_d{damp}"] = float((la - lb).abs().median())
            rec[f"pivot_logdiff_rows_d{damp}"] = float((la - la.mean(0, keepdim=True)).abs().median())
            ps = 1 / torch.diag(chol_upper_inv(H_shared, damp)).pow(2)
            rec[f"pivot_logdiff_row_vs_shared_d{damp}"] = float((la - (ps / ps.mean()).log()).abs().median())

            costs = {k: 0.0 for k in ("rtn", "shared", "tokw", *groups, "row", "oracle")}
            U_shared, U_tokw = chol_upper_inv(H_shared, damp), chol_upper_inv(H_tokw, damp)
            U_group = {g: {c: chol_upper_inv(h, damp) for c, h in hs.items()} for g, hs in H_group.items()}
            for i in rows:
                i = int(i)
                w = W[i]
                sc, z, maxq = grid_minmax(w, bits)
                HB = H_rowB[i]
                ev = lambda q: float((w - q) @ HB @ (w - q))
                costs["rtn"] += ev(quant(w, sc, z, maxq))
                costs["shared"] += ev(gptq_row(w, U_shared, sc, z, maxq))
                costs["tokw"] += ev(gptq_row(w, U_tokw, sc, z, maxq))
                for g, lab in groups.items():
                    costs[g] += ev(gptq_row(w, U_group[g][int(lab[i])], sc, z, maxq))
                costs["row"] += ev(gptq_row(w, chol_upper_inv(H_rowA[i], damp), sc, z, maxq))
                costs["oracle"] += ev(gptq_row(w, chol_upper_inv(HB, damp), sc, z, maxq))
            rec[f"cost_B_d{damp}"] = costs
            rec[f"cost_B_rel_rtn_d{damp}"] = {k: v / costs["rtn"] for k, v in costs.items()}
        rows_out.append(rec)
        print(json.dumps(rec), flush=True)
        OUT.write_text(json.dumps({"model": "facebook/opt-125m", "budget": BUDGET, "seed": SEED, "groupsize": GS,
                                   "n_seqs": NSEQ, "damps": DAMPS, "k_means": K_MEANS, "rows": rows_out,
                                   "git": GIT}, indent=2))


if __name__ == "__main__":
    main()
