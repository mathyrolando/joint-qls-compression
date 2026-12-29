#!/usr/bin/env python3
"""
¿El modelo del tubo ordena bien las S candidatas aunque no dé los valores? (2026-12-13). Mecánica de
compare_s_choice.py: entradas del modelo ORIGINAL, b uniforme por pasada, vara H_w, bloques pares (0, 2, ..., 10).

Pregunta. El intervalo [l, u] del tubo perdía como grilla contra el de ADMM-H, pero la S que elige el tubo le gana a la
S por magnitud con el cuantizador final (compare_s_choice: 0.963 / 0.908 / 0.854). Hipótesis: el modelo del tubo sirve
para ordenar opciones (qué S es mejor) y no para dar valores (cuánto error queda).

Por matriz, con la L0 del método fija y el mismo número de entradas k_c = nnz(S0), siete S candidatas:
  tube      la S0 del método
  mag       top-k_c de |W - L0| d (puntaje de Wanda, como naive_S)
  mix25/50/75  top-k_c de (1 - t) rango_tubo + t rango_mag, t = 0.25, 0.5, 0.75
  swap25/50 S0 con 25% / 50% de sus entradas cambiadas al azar por entradas del top-4k_c de magnitud que no están en S0
  second    las entradas k_c + 1 a 2 k_c del puntaje del tubo
Rango_tubo = p_j exceso^2 con el intervalo reajustado para S0. Cada S se cuantiza a 4 bits.
  pred      modelo del tubo, min sobre (l, u) con L0 y la máscara fijas (Adam, 3 x 150 pasos, como el tubo)
  real      f_best de joint_q_free_scale(W - L0, S_init = S) (el cuantizador del método, vara H_w)
  real_h    f del arranque ADMM-H de esa misma llamada (el cuantizador viejo)

Medidas por matriz: Spearman(pred, real) y (pred, real_h) sobre las 7 candidatas; si el mínimo de pred coincide con el
de real; pendiente de log real contra log pred (mínimos cuadrados, 7 puntos): 1 si el modelo da bien las diferencias
relativas, < 1 si las exagera.

Predicción (escrita el 12-13 antes de correr):
  Spearman(pred, real), mediana por matriz: >= 0.8 a 3 bits, >= 0.7 a 2 bits.
  El mínimo de pred coincide con el de real en >= 50% de las matrices.
  tube es la mejor de las 7 según real en >= 50% de las matrices.
  Pendiente mediana entre 0.2 y 0.7 (el modelo exagera las diferencias, porque no ve que el cuantizador compensa
  entre columnas).
  Spearman(pred, real_h) menor que con real (con ADMM-H, sin L, la magnitud le ganaba al tubo el 11-20).
Regla:
  Spearman >= 0.7 en los dos anchos y pendiente < 0.8 o > 1.25: confirmada (ordena, no da valores).
  Spearman >= 0.7 y pendiente entre 0.8 y 1.25: el modelo también da las diferencias relativas; lo que falla en el
  intervalo como grilla es otra cosa (nivel absoluto o cascada) y la hipótesis cae en su mitad de "valores".
  Spearman < 0.5 en algún ancho: el modelo no ordena las S; la ventaja del tubo sobre la magnitud no la explica el
  modelo y la hipótesis cae.

Uso (desde la raíz del repositorio):  python tube_rank_s.py [--bits 2 3] [--blocks 12] [--every 2] [--tag _smoke]
Escribe results/tube_rank_s_s42<tag>.json después de cada b (retoma los b ya hechos).
"""
from __future__ import annotations
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

import joint_admm
from engine import sparse_bits, quantize_sparse_unstructured
from joint_admm import Metric
from joint_q_free_scale import joint_q_free_scale
from pipeline import DEV, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from joint_cascade import ARM_CFGS
from tube import group_extremes, excess, tube_loss
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
RANK, SEED, G = 16, 42, 256
CANDS = ("tube", "mag", "mix25", "mix50", "mix75", "swap25", "swap50", "second")
RECORDS = []
STATE = {"call": 0, "every": 2}


def s_bits(S):
    m, n = S.shape
    return sparse_bits(m, n, S, "unstructured", 4, "rowcount", 0)["total"] / (m * n)


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den > 0 else float("nan")


def slope(x, y):
    lx, ly = [math.log(v) for v in x], [math.log(v) for v in y]
    mx, my = statistics.mean(lx), statistics.mean(ly)
    den = sum((a - mx) ** 2 for a in lx)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / den if den > 0 else float("nan")


def topk_mask(score, k):
    flat = score.flatten()
    idx = torch.topk(flat, k).indices
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask[idx] = True
    return mask.view_as(score)


def pct_rank(score):
    flat = score.flatten()
    r = torch.empty_like(flat)
    r[torch.argsort(flat)] = torch.arange(flat.numel(), device=flat.device, dtype=flat.dtype)
    return (r / max(flat.numel() - 1, 1)).view_as(score)


def wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    assert rank == RANK and groupsize == G
    call = STATE["call"]
    STATE["call"] += 1
    maxq = 2 ** wbits - 1
    K0 = torch.round(Q0 / scale0 + zero0).clamp(0, maxq)
    passthrough = {"W_approx": W.clone(), "Q": Q0, "L": L0, "S": S0, "Q_idx": K0 - zero0, "Q_zero": zero0,
                   "Q_scale": scale0, "joint_f_init": 0.0, "joint_f": 0.0, "joint_phase_f": 0.0,
                   "joint_best_stage": "init", "joint_best_it": -1, "joint_refreshed": None, "joint_cond": None,
                   "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}
    if (call // 6) % STATE["every"] != 0:
        return passthrough
    t0 = time.time()
    m, n = W.shape
    Wf, Lf = W.float(), L0.float()
    R = Wf - Lf
    # Modelo del tubo, igual que tube_compress (pivotes de GPTQ en la H del motor, normalizado por sigma de W).
    L_H, _ = eng.get_cholesky()
    U_h = torch.linalg.cholesky(torch.cholesky_inverse(L_H), upper=True)
    p = torch.diag(U_h).pow(-2)
    p_mean = p.mean()
    p = p / p_mean
    grp = torch.arange(n, device=W.device) // G
    A = torch.zeros(int(grp.max()) + 1, device=W.device).index_add(0, grp, p)
    width_coef = 1.0 / (12 * (2 ** wbits - 1) ** 2)
    sigma = Wf.std().clamp(min=1e-12)
    Tn = R / sigma
    to_func = float(sigma ** 2 * p_mean)

    def predict(mask):
        lo, hi = group_extremes(Tn.masked_fill(mask, 0.0), G)
        lo, hi = (0.85 * lo).requires_grad_(), (0.85 * hi).requires_grad_()
        with torch.enable_grad():
            for _r in range(3):
                opt = torch.optim.Adam([lo, hi], lr=3e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 150)
                for _s in range(150):
                    opt.zero_grad()
                    w_, o_ = tube_loss(Tn, lo, hi, grp, p, A, width_coef, mask)
                    (w_ + o_).backward()
                    opt.step()
                    sched.step()
                    with torch.no_grad():
                        lo.clamp_(max=0)
                        hi.clamp_(min=0)
        with torch.no_grad():
            w_, o_ = tube_loss(Tn, lo, hi, grp, p, A, width_coef, mask)
        return float(w_ + o_) * to_func, lo.detach(), hi.detach()

    mask_tube = S0 != 0
    kc = int(mask_tube.sum().item())
    _, lo0, hi0 = predict(mask_tube)
    tube_score = p.unsqueeze(0) * excess(Tn, lo0, hi0, grp).pow(2)
    met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)
    mag_score = R.abs() * met.d
    rt, rm = pct_rank(tube_score), pct_rank(mag_score)
    gen = torch.Generator(device="cpu").manual_seed(SEED + call)

    def swap(frac):
        on = mask_tube.flatten().nonzero().squeeze(1).cpu()
        pool = topk_mask(mag_score, min(4 * kc, mag_score.numel())).flatten() & ~mask_tube.flatten()
        pool = pool.nonzero().squeeze(1).cpu()
        nsw = min(int(frac * kc), pool.numel())
        drop = on[torch.randperm(on.numel(), generator=gen)[:nsw]]
        add = pool[torch.randperm(pool.numel(), generator=gen)[:nsw]]
        mk = mask_tube.flatten().clone()
        mk[drop.to(mk.device)] = False
        mk[add.to(mk.device)] = True
        return mk.view_as(mask_tube)

    order = torch.argsort(tube_score.flatten(), descending=True)
    second = torch.zeros(m * n, dtype=torch.bool, device=W.device)
    second[order[kc:2 * kc]] = True
    masks = {"tube": mask_tube, "mag": topk_mask(mag_score, kc),
             "mix25": topk_mask(0.75 * rt + 0.25 * rm, kc), "mix50": topk_mask(0.5 * rt + 0.5 * rm, kc),
             "mix75": topk_mask(0.25 * rt + 0.75 * rm, kc), "swap25": swap(0.25), "swap50": swap(0.5),
             "second": second.view(m, n)}
    rec = {"wbits": wbits, "kc": kc, "pred": {}, "real": {}, "real_h": {}, "bits_S": {}, "shared_tube": {}}
    for name in CANDS:
        mk = masks[name]
        rec["pred"][name] = predict(mk)[0]
        S = quantize_sparse_unstructured((R * mk).to(W.dtype), mk, eng.H, 4)
        o = joint_q_free_scale(eng, W - L0, k, wbits, G, S_init=S)
        rec["real"][name] = o["f_best"]
        rec["real_h"][name] = o["f_naive"]
        rec["bits_S"][name] = s_bits(o["S"])
        rec["shared_tube"][name] = (mk & mask_tube).sum().item() / max(kc, 1)
    pr, re, rh = ([rec[key][c] for c in CANDS] for key in ("pred", "real", "real_h"))
    rec["spearman"] = spearman(pr, re)
    rec["spearman_h"] = spearman(pr, rh)
    rec["slope"] = slope(pr, re)
    rec["slope_h"] = slope(pr, rh)
    rec["argmin_match"] = CANDS[pr.index(min(pr))] == CANDS[re.index(min(re))]
    rec["best_real"] = CANDS[re.index(min(re))]
    rec["best_pred"] = CANDS[pr.index(min(pr))]
    rec["seconds"] = time.time() - t0
    RECORDS.append(rec)
    print("mat", call, (m, n), wbits, f"rho {rec['spearman']:.2f} (h {rec['spearman_h']:.2f})",
          f"pend {rec['slope']:.2f}", rec["best_pred"], rec["best_real"],
          {c: round(rec["real"][c] / rec["real"]["tube"], 3) for c in CANDS}, f"{rec['seconds']:.0f} s", flush=True)
    return passthrough


def summarize(recs, names):
    def med(key):
        v = [r[key] for r in recs if not math.isnan(r[key])]
        return statistics.median(v) if v else float("nan")
    out = {"n": len(recs), "spearman_median": med("spearman"), "spearman_h_median": med("spearman_h"),
           "slope_median": med("slope"), "slope_h_median": med("slope_h"),
           "argmin_match": sum(r["argmin_match"] for r in recs),
           "best_real": {c: sum(r["best_real"] == c for r in recs) for c in CANDS},
           "best_pred": {c: sum(r["best_pred"] == c for r in recs) for c in CANDS},
           "real_over_tube_median": {c: statistics.median(r["real"][c] / r["real"]["tube"] for r in recs)
                                     for c in CANDS},
           "pred_over_tube_median": {c: statistics.median(r["pred"][c] / r["pred"]["tube"] for r in recs)
                                     for c in CANDS},
           "bits_S_median": {c: statistics.median(r["bits_S"][c] for r in recs) for c in CANDS},
           "shared_tube_median": {c: statistics.median(r["shared_tube"][c] for r in recs) for c in CANDS},
           "spearman_by_type": {t: statistics.median(r["spearman"] for r, n_ in zip(recs, names) if n_ == t)
                                for t in sorted(set(names))}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    STATE["every"] = args.every
    out_path = RESULTS / f"tube_rank_s_s{SEED}{args.tag}.json"
    joint_admm.joint_admm = wrapper
    result = json.loads(out_path.read_text()) if out_path.exists() else {"git": GIT, "seed": SEED, "by_bits": {}}
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
    for b in args.bits:
        if str(b) in result["by_bits"]:
            print("ya hecho", b, flush=True)
            continue
        RECORDS.clear()
        STATE["call"] = 0
        set_seed(SEED)
        model = get_opt("facebook/opt-125m")
        model.model.decoder.layers = model.model.decoder.layers[:args.blocks]
        bit_map = {f"{i}.{n}": b for i in range(args.blocks)
                   for n in ("self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.out_proj",
                             "fc1", "fc2")}
        cfg = dict(ARM_CFGS["ref"], cross_seed=SEED + 21, joint="hw")
        assert cfg["r"] == RANK
        t0 = time.time()
        out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw, **cfg)
        stats = [s for s in out["layer_stats"] if (s["layer_idx"] % args.every) == 0]
        assert len(stats) == len(RECORDS), (len(stats), len(RECORDS))
        names = [s["layer_name"].split(".")[-1] for s in stats]
        summ = summarize(RECORDS, names)
        print("summary", b, json.dumps(summ), flush=True)
        result["by_bits"][str(b)] = {"git": GIT, "seconds": time.time() - t0, "summary": summ,
                                     "per_matrix": [{"layer_idx": s["layer_idx"], "layer_name": s["layer_name"], **rec}
                                                    for s, rec in zip(stats, RECORDS)]}
        out_path.write_text(json.dumps(result, indent=2))
        print("escrito", out_path, b, f"{time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
