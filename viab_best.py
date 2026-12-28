#!/usr/bin/env python3
"""
Vía B en orden sobre la mejor versión y sobre la referencia, ambas con L (2026-11-30). Copia de viab_seq.py.

Pregunta: ¿la mejor versión (tubo r = 16 elige L y S, Q con joint_q_free_scale sobre W - L - S con S fija) le gana
en el modelo a la referencia (tubo r = 16 + ADMM-H), sin y con la corrección en orden?
Brazos, OPT-125M, mapa K-FAC a 3.0 bits (rd_alloc.json), semilla 42, g = 256, k = 0.25%, S a 4 bits, L a 3 bits,
H_w, una realización:
  ref   tubo r = 16 + ADMM-H (la referencia de joint_cascade y fisher_alloc, KL val 0.2212)
  best  mismo tubo; por el gancho joint= de tube_compress, joint_q_free_scale(W - L, S_init = S) en lugar de la Q de
        ADMM-H; mismos L y S, así que mismos bits
y cada uno + B (pasada en orden de viab_seq). Agregado: f por matriz en H_w de best contra la Q de ADMM-H sobre las
mismas entradas (las de la cascada de best).

Predicción (escrita antes de correr): best / ref KL val entre -3% y +3%; best+B / best entre -8% y -15%;
best+B / ref+B entre -5% y -15%.
Regla: si best+B le gana a ref+B por 3% o más, la mejor versión pasa a ser el método de la tesis (una realización,
dicho). Si no, la tesis presenta la mejora por matriz y dice que no llega al modelo.

Uso (desde la raíz del repositorio):  python viab_best.py

Partición del daño (python viab_best.py --arms best --tag _part --save-B --partition): repite la corrección sobre best, guarda los pesos
corregidos en checkpoints/viab_best_best_B.pt y parte el daño previsto en las 16 secuencias no vistas, antes y
después de corregir, en lo propio de cada matriz (1/2 sum_j E[s_j^2]) y los cruces (sum_{i<j} E[s_i s_j]), estos
también por distancia entre bloques. Predicción, escrita antes de correr:
cruces antes 15 a 30% del daño; después, lo propio cambia entre -5 y +15% y los cruces bajan al menos 0.04 y quedan
en cero o negativos; al menos dos tercios de la baja (0.197 -> 0.139) viene de los cruces. Controles: KL val
corregida 0.159 y propio + cruces = daño total (0.197 y 0.139) dentro de 1%.
"""
from __future__ import annotations
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.func import functional_call, jvp

import joint_admm
import pipeline
import cascade_v3
from joint_q_free_scale import joint_q_free_scale
from joint_admm import Metric
from test_shift import TUBE
from pipeline import DEV, find_sublayers, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from cascade_fisher import kl_val, N_EVAL
from viab_ceiling import Seq, requant, _orig_tube
from provenance import GIT

LAB = Path(__file__).resolve().parent
SEED, SEQ, K, BUDGET = 42, 2048, 8, 3.0
FIT, HELD = range(0, 24), range(24, 40)
OUT = LAB / "results" / "viab_best_b3.0_s42.json"  # --tag lo cambia
KL_REF = {"ref": 0.2212, "best": None}
BASE = dict(TUBE, quantizer="admm_h", grid="search", true_sequential=True)
ARM_CFGS = {"ref": dict(BASE), "best": dict(BASE, joint="hw")}
STATS = {}


def best_wrapper(eng, W, Q0, scale0, zero0, L0, S0, k, wbits, groupsize, rank, **_):
    """Q de joint_q_free_scale sobre W - L con la S del tubo fija; L y S no cambian, así que los bits tampoco."""
    out = joint_q_free_scale(eng, W - L0, k, wbits, groupsize, S_init=S0)
    if RECORD["on"]:
        met = Metric(None, eng.H.float(), W.device, 0.01, col_scale=True)
        f_ref = met.f((Q0 + S0 - (W - L0)) * met.d)  # Q de ADMM-H del tubo, mismas entradas y misma vara
        RECORD["rows"].append({"wbits": wbits, "f_admmh": f_ref, "f_best": out["f_best"],
                               "best_stage": out["best_stage"]})
    Q = out["Q"]
    return {"W_approx": Q + L0 + S0, "Q": Q, "L": L0, "S": S0, "Q_idx": None, "Q_zero": None, "Q_scale": None,
            "joint_f_init": out["f_naive"], "joint_f": out["f_best"], "joint_phase_f": out["f_phase"],
            "joint_best_stage": out["best_stage"], "joint_best_it": None, "joint_refreshed": None,
            "joint_cond": None, "joint_pairswap": None, "joint_support_kept": 1.0, "joint_history": []}


RECORD = {"on": False, "rows": []}


def cascade(arm, dataloader, tokw, bit_map):
    model = get_opt("facebook/opt-125m")
    key_of = {id(lin): f"{i}.{n}" for i, layer in enumerate(model.model.decoder.layers)
              for n, lin in find_sublayers(layer).items()}
    st = {}

    def wrapper(eng, **kw):
        res = _orig_tube(eng, **kw)
        d = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in eng.__dict__.items() if k != "layer"}
        st[key_of[id(eng.layer)]] = {"eng": d, "kw": kw, "W": res["W_approx"].half().cpu(), "bits": res["bits"],
                                     "numel": res["W_approx"].numel()}
        return res

    pipeline.tube_compress = wrapper
    RECORD.update(on=True, rows=[])
    set_seed(SEED)
    out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw,
                               cross_seed=SEED + 21, **ARM_CFGS[arm])
    pipeline.tube_compress = _orig_tube
    RECORD["on"] = False
    return model, st, out["avg_effective_bits"], list(RECORD["rows"])


def avg_bits(st, bits):
    return sum(st[k]["numel"] * bits[k] for k in st) / sum(st[k]["numel"] for k in st)


def partition(model, lin_of, keys, make, W0, Wd):
    """Daño previsto en HELD partido en propio y cruces por distancia entre bloques, para los pesos Wd."""
    n_blk = 1 + max(lin_of[k][0] for k in keys)
    own = total = 0.0
    cross_d = [0.0] * n_blk
    for si in HELD:
        sq = make(si)
        S_blk = [0.0] * n_blk
        for k in keys:
            sk = sq.s(model, lin_of, k, Wd[k] - W0[k]).double()
            own += 0.5 * float((sk * sk).sum())
            b = lin_of[k][0]
            S_blk[b] = S_blk[b] + sk
            cross_d[0] -= 0.5 * float((sk * sk).sum())
        tot = sum(x for x in S_blk if torch.is_tensor(x))
        total += 0.5 * float((tot * tot).sum())
        for a in range(n_blk):
            cross_d[0] += 0.5 * float((S_blk[a] * S_blk[a]).sum())
            for b in range(a + 1, n_blk):
                cross_d[b - a] += float((S_blk[a] * S_blk[b]).sum())
        del sq, S_blk, tot
    n = len(HELD) * SEQ * K
    cross_d = [c / n for c in cross_d]
    return {"total": total / n, "own": own / n, "cross": sum(cross_d), "cross_by_dist": cross_d,
            "cross_d0": cross_d[0], "cross_d1": cross_d[1], "cross_d2plus": sum(cross_d[2:])}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["best", "ref"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--save-B", action="store_true")
    ap.add_argument("--partition", action="store_true")
    args = ap.parse_args()
    OUT = LAB / "results" / f"viab_best_b3.0_s42{args.tag}.json"
    t0 = time.time()
    joint_admm.joint_admm = best_wrapper  # brazo best: tube_compress con joint="hw" llama a joint_q_free_scale
    bit_map = next(x["bit_map"] for x in json.loads((LAB / "results" / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    orig = get_opt("facebook/opt-125m").to(DEV).eval()
    with torch.no_grad():
        ref_lp = [torch.log_softmax(orig(b).logits.float(), -1).half().cpu() for b in batches]
    del orig
    torch.cuda.empty_cache()
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)

    result = json.loads(OUT.read_text()) if OUT.exists() else {"git": GIT, "arms": {}}
    for arm in args.arms:  # best primero: prueba el gancho al principio
        if arm in result["arms"]:
            print("ya está:", arm, flush=True)
            continue
        stf = LAB / "checkpoints" / f"viab_best_{arm}.pt"
        if stf.exists():
            S = torch.load(stf, weights_only=False)
        else:
            qm, st, bits, rows = cascade(arm, dataloader, tokw, bit_map)
            qm = qm.to(DEV).eval()
            with torch.no_grad():
                kl0 = kl_val(qm, ref_lp, batches)
            del qm
            torch.cuda.empty_cache()
            S = {"st": st, "bits": bits, "kl_val": kl0, "git": GIT, "rows": rows}
            torch.save(S, stf)
        st = S["st"]
        keys = list(st)
        print(f"[{arm}] cascada: bits {S['bits']:.4f}, KL val {S['kl_val']:.4f} (referencia previa {KL_REF[arm]})  "
              f"{time.time() - t0:.0f} s", flush=True)
        ctrl = {}
        for k in (keys[0], "5.fc2", keys[-1]):
            Wr, _ = requant(st[k], st[k]["eng"]["W_orig"])
            ctrl[k] = float((Wr.float() - st[k]["W"].float()).abs().max())
        print(f"[{arm}] control a = 0:", ctrl, flush=True)
        permat = {}
        if S.get("rows"):
            rws = S["rows"]
            rat = [x["f_best"] / x["f_admmh"] for x in rws]
            permat = {"n": len(rat), "best_vs_admmh_median": statistics.median(rat),
                      "better": sum(x < 1 for x in rat),
                      "by_bits": {str(b): statistics.median(x["f_best"] / x["f_admmh"] for x in rws if x["wbits"] == b)
                                  for b in sorted({x["wbits"] for x in rws})},
                      "rows": [dict(key=kk, **x) for kk, x in zip(keys, rws)]}
            print(f"[{arm}] por matriz best / ADMM-H: mediana {permat['best_vs_admmh_median']:.3f}, "
                  f"mejor en {permat['better']} de {len(rat)}, por bits {permat['by_bits']}", flush=True)

        model = get_opt("facebook/opt-125m").float().to(DEV).eval()
        model.config.use_cache = False
        lin_of = {f"{i}.{n}": (i, n, l) for i, layer in enumerate(model.model.decoder.layers)
                  for n, l in find_sublayers(layer).items()}
        W0 = {k: lin_of[k][2].weight.detach() for k in keys}
        cur = {k: st[k]["W"].float().to(DEV) for k in keys}
        cal = [b[0].to(DEV) for b in dataloader[:40]]
        params = {n: q.detach() for n, q in model.named_parameters()}
        pname = {k: f"model.decoder.layers.{lin_of[k][0]}.{lin_of[k][1]}.weight" for k in keys}
        n_tok = SEQ * K

        def make(i):
            return Seq(model, cal[i], torch.Generator(device=DEV).manual_seed(SEED + 17 + i))

        def r_of(sq):
            tang = {n: torch.zeros_like(q) for n, q in params.items()}
            for k in keys:
                tang[pname[k]] = cur[k] - W0[k]
            with torch.no_grad():
                _, dz = jvp(lambda ps: functional_call(model, ps, (sq.b,), {"use_cache": False}).logits.float(),
                            (params,), (tang,))
            dz = dz[0]
            return dz.gather(1, sq.y) - (sq.p * dz).sum(1, keepdim=True)

        R = [r_of(make(si)) for si in range(40)]
        f_base = {"fit": 0.5 * float(sum((R[i] ** 2).sum() for i in FIT)) / (len(FIT) * n_tok),
                  "held": 0.5 * float(sum((R[i] ** 2).sum() for i in HELD)) / (len(HELD) * n_tok)}
        print(f"[{arm}] daño base: ajuste {f_base['fit']:.5f}, no vista {f_base['held']:.5f}", flush=True)

        per, bits_new = {}, {k: st[k]["bits"] for k in keys}
        for mi, k in enumerate(keys):
            E = cur[k] - W0[k]
            B = torch.zeros_like(E)
            for si in FIT:
                sq = make(si)
                sk = sq.s(model, lin_of, k, E)
                B += sq.grad(model, lin_of, k, R[si] - sk) / (len(FIT) * n_tok)
                del sq
            Kh = st[k]["eng"]["H"].to(DEV).double()
            Kh += 0.01 * Kh.diagonal().mean() * torch.eye(Kh.shape[0], device=DEV, dtype=Kh.dtype)
            D = -(B.double() @ torch.linalg.inv(Kh)).float()
            del Kh, B
            c1 = c2 = 0.0
            for si in FIT:
                sq = make(si)
                u = sq.s(model, lin_of, k, D)
                c1 += float((R[si] * u).sum())
                c2 += float((u * u).sum())
                del sq
            a = -c1 / c2
            Wn, bn = requant(st[k], st[k]["eng"]["W_orig"] + a * D.cpu())
            V = Wn.float().to(DEV) - cur[k]
            vs, rv, vv = {}, 0.0, 0.0
            for si in FIT:
                sq = make(si)
                v = sq.s(model, lin_of, k, V)
                vs[si] = v
                rv += float((R[si] * v).sum())
                vv += float((v * v).sum())
                del sq
            delta = (rv + 0.5 * vv) / (len(FIT) * n_tok)
            acc = delta < 0
            if acc:
                cur[k] = Wn.float().to(DEV)
                bits_new[k] = bn
                for si in FIT:
                    R[si] = R[si] + vs[si]
            per[k] = {"alpha": a, "step_rel": float((a * D).norm() / W0[k].norm()),
                      "gain_cont_pred": -0.5 * c1 * c1 / c2 / (len(FIT) * n_tok), "delta_q": delta,
                      "accepted": bool(acc), "bits_old": st[k]["bits"], "bits_new": bn}
            del vs, V, D
            torch.cuda.empty_cache()
            print(f"[{arm}] {mi + 1}/72 {k}: a {a:.3g}, paso {per[k]['step_rel']:.3f}, Delta {delta:.2e} "
                  f"({'sí' if acc else 'no'})  {time.time() - t0:.0f} s", flush=True)

        f_new = {"fit": 0.0, "held": 0.0}
        for si in range(40):
            r = r_of(make(si))
            f_new["fit" if si in FIT else "held"] += 0.5 * float((r ** 2).sum())
        f_new = {"fit": f_new["fit"] / (len(FIT) * n_tok), "held": f_new["held"] / (len(HELD) * n_tok)}
        part = None
        if args.partition:
            base_w = {k: st[k]["W"].float().to(DEV) for k in keys}
            part = {"before": partition(model, lin_of, keys, make, W0, base_w),
                    "after": partition(model, lin_of, keys, make, W0, cur)}
            del base_w
            for nm, pp in part.items():
                print(f"[{arm}] partición {nm}: total {pp['total']:.5f}, propio {pp['own']:.5f}, cruces "
                      f"{pp['cross']:.5f} (d0 {pp['cross_d0']:.5f}, d1 {pp['cross_d1']:.5f}, "
                      f"d2+ {pp['cross_d2plus']:.5f})  {time.time() - t0:.0f} s", flush=True)
        if args.save_B:
            torch.save({"W": {k: cur[k].half().cpu() for k in keys}, "bits": bits_new, "git": GIT},
                       LAB / "checkpoints" / f"viab_best_{arm}_B.pt")
        del model, R, params
        torch.cuda.empty_cache()
        qm = get_opt("facebook/opt-125m").to(DEV).eval()
        lin2 = {f"{i}.{n}": l for i, layer in enumerate(qm.model.decoder.layers) for n, l in find_sublayers(layer).items()}
        for k in keys:
            lin2[k].weight.data.copy_(cur[k].half())
        with torch.no_grad():
            kl_b = kl_val(qm, ref_lp, batches)
        del qm, cur
        torch.cuda.empty_cache()
        result["arms"][arm] = {
            "git": GIT, "git_state": S["git"], "control_a0": ctrl, "kl_val": S["kl_val"], "kl_val_B": kl_b,
            "kl_val_B_rel": kl_b / S["kl_val"] - 1, "bits": S["bits"],
            "bits_avg_base": avg_bits(st, {k: st[k]["bits"] for k in keys}), "bits_avg_B": avg_bits(st, bits_new),
            "f_base": f_base, "f_B": f_new, "partition_held": part, "per_matrix_f": permat, "n_accepted": sum(p["accepted"] for p in per.values()), "per_matrix": per,
            "seconds": time.time() - t0}
        print(f"[{arm}] KL val {S['kl_val']:.4f} -> {kl_b:.4f} ({100 * (kl_b / S['kl_val'] - 1):+.1f}%), "
              f"daño no vista {f_base['held']:.5f} -> {f_new['held']:.5f}", flush=True)
        OUT.write_text(json.dumps(result, indent=1))
    if not {"ref", "best"} <= set(result["arms"]):
        print("escrito", OUT, f"{time.time() - t0:.0f} s")
        return
    a, v = result["arms"]["ref"], result["arms"]["best"]
    result["summary"] = {"bestB_vs_best": v["kl_val_B"] / v["kl_val"] - 1,
                         "refB_vs_ref": a["kl_val_B"] / a["kl_val"] - 1,
                         "bestB_vs_refB": v["kl_val_B"] / a["kl_val_B"] - 1,
                         "best_vs_ref": v["kl_val"] / a["kl_val"] - 1}
    print(json.dumps(result["summary"], indent=1), flush=True)
    OUT.write_text(json.dumps(result, indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
