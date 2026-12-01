#!/usr/bin/env python3
"""
Vía B en orden sobre v3 y sobre el actual (2026-11-24).

Pregunta: ¿v3 reemplaza a ADMM-H como cuantizador si el error de cada matriz se apunta contra los cruces?
viab_ceiling mostró que el corrimiento con escala exacta gana de a una matriz (72 de 72) y explota si se aplican
todas juntas, porque cada una corrige el mismo error total. Acá se aplica en orden: cada matriz corrige solo lo que
dejaron las anteriores y r se actualiza antes de pasar a la siguiente.

Bases: las cascadas de cascade_v3.py en la realización 0 (sin L, mapa K-FAC a 3.0 bits, g = 256, k = 0.25%, S a 4
bits, H_w): actual (tubo r = 0 + ADMM-H) y v3 (joint_qs_v3). Se guarda por matriz el estado del motor para recuantizar.

Pasada, en el orden de la cascada, con el daño de segundo orden del original (etiquetas muestreadas, K por token)
sobre las secuencias de ajuste (calibración 0 a 23):
  B_i = E[(r - s_i) g_i];  D_i = -B_i K_i^{-1} (K_i = H_w de la cascada, amortiguación 1%)
  a* = -c1/c2,  c1 = E[r u], c2 = E[u^2], u = <g_i, D_i>
  recuantizar con el método del brazo sobre W_i + a* D_i (mismos bits nominales)
  Delta = E[r v] + 1/2 E[v^2], v = <g_i, W_nuevo - W_viejo>; si Delta < 0 se acepta y r += v
Medidas: KL val de los cuatro modelos (actual, v3, actual+B, v3+B), daño total en ajuste y en calibración 24 a 39
(no vista), bits medios. Controles: KL val de las bases como cascade_v3 (0.2473 y 0.2430, dentro de 1%) y
recuantizar con a = 0 reproduce los pesos.

Predicción: v3+B / v3 KL val -5 a -12%; actual+B / actual -1 a -5%; v3+B / actual+B -3 a -10%.
Regla: si v3+B le gana a actual+B por 3% o más, 3 realizaciones; si se sostiene, v3 pasa a ser el cuantizador.
Si no, v3 se cierra.

Uso (desde la raíz del repositorio):  python viab_seq.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch
from torch.func import functional_call, jvp

import joint_admm
import pipeline
import cascade_v3
from pipeline import DEV, find_sublayers, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from cascade_fisher import kl_val, N_EVAL
from viab_ceiling import Seq, requant, _orig_tube
from provenance import GIT

LAB = Path(__file__).resolve().parent
SEED, SEQ, K, BUDGET = 42, 2048, 8, 3.0
FIT, HELD = range(0, 24), range(24, 40)
OUT = LAB / "results" / "viab_seq_b3.0_s42.json"
KL_REF = {"actual": 0.2473, "v3": 0.2430}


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
    set_seed(SEED)
    out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw,
                               cross_seed=SEED + 21, **cascade_v3.ARM_CFGS[arm])
    pipeline.tube_compress = _orig_tube
    return model, st, out["avg_effective_bits"]


def avg_bits(st, bits):
    return sum(st[k]["numel"] * bits[k] for k in st) / sum(st[k]["numel"] for k in st)


def main():
    t0 = time.time()
    joint_admm.joint_admm = cascade_v3.wrapper  # brazo v3: tube_compress con joint="hw" llama a joint_qs_v3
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
    for arm in ("actual", "v3"):
        if arm in result["arms"]:
            print("ya está:", arm, flush=True)
            continue
        stf = LAB / "checkpoints" / f"viab_seq_{arm}.pt"
        if stf.exists():
            S = torch.load(stf, weights_only=False)
        else:
            qm, st, bits = cascade(arm, dataloader, tokw, bit_map)
            qm = qm.to(DEV).eval()
            with torch.no_grad():
                kl0 = kl_val(qm, ref_lp, batches)
            del qm
            torch.cuda.empty_cache()
            S = {"st": st, "bits": bits, "kl_val": kl0, "git": GIT}
            torch.save(S, stf)
        st = S["st"]
        keys = list(st)
        print(f"[{arm}] cascada: bits {S['bits']:.4f}, KL val {S['kl_val']:.4f} (cascade_v3 {KL_REF[arm]})  "
              f"{time.time() - t0:.0f} s", flush=True)
        ctrl = {}
        for k in (keys[0], "5.fc2", keys[-1]):
            Wr, _ = requant(st[k], st[k]["eng"]["W_orig"])
            ctrl[k] = float((Wr.float() - st[k]["W"].float()).abs().max())
        print(f"[{arm}] control a = 0:", ctrl, flush=True)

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
            "f_base": f_base, "f_B": f_new, "n_accepted": sum(p["accepted"] for p in per.values()), "per_matrix": per,
            "seconds": time.time() - t0}
        print(f"[{arm}] KL val {S['kl_val']:.4f} -> {kl_b:.4f} ({100 * (kl_b / S['kl_val'] - 1):+.1f}%), "
              f"daño no vista {f_base['held']:.5f} -> {f_new['held']:.5f}", flush=True)
        OUT.write_text(json.dumps(result, indent=1))
    a, v = result["arms"]["actual"], result["arms"]["v3"]
    result["summary"] = {"v3B_vs_v3": v["kl_val_B"] / v["kl_val"] - 1,
                         "actualB_vs_actual": a["kl_val_B"] / a["kl_val"] - 1,
                         "v3B_vs_actualB": v["kl_val_B"] / a["kl_val_B"] - 1,
                         "v3_vs_actual": v["kl_val"] / a["kl_val"] - 1}
    print(json.dumps(result["summary"], indent=1), flush=True)
    OUT.write_text(json.dumps(result, indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
