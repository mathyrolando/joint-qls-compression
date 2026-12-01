#!/usr/bin/env python3
"""
Vía B, techo (2026-11-23).

¿Cuánto baja el daño total de segundo orden si cada matriz apunta su error contra los cruces con TODAS las otras,
con la escala del paso medida exacta? Antecedente: cross_term_check (11-09) con los cruces solo con las anteriores,
por token y con curvatura aproximada, dio alpha* 0.000 a 0.017 y 0.1 a 1.5% de ganancia; con alpha = 1 el modelo
explotó (cascade_fisher_x).

Daño (modelo original, etiquetas y muestreadas de p, K por token):  f = 1/2 E[r^2],  r = sum_j s_j,
s_j = <g_j, E_j>,  g_j = grad_{W_j} log p(y).  Para la matriz i con las otras fijas:
  B_i = E[(r - s_i) g_i]                 (cruces con todas las otras, exacto)
  D_i = -B_i K_i^{-1}                    (K_i = H_w de la cascada, con amortiguación 1%)
  f(E_i + a D_i) = f + a c1 + a^2 c2 / 2,  c1 = E[r u_i], c2 = E[u_i^2], u_i = <g_i, D_i>;  a* = -c1/c2
Continuo: ganancia -(c1^2 / 2 c2), a* medido en la muestra de ajuste y evaluado también en la no vista.
Cuantizado: el método de la matriz (tubo + ADMM-H, misma opción, mismos bits) sobre el target W + a D_i, con
a = a*; cambio exacto del daño Delta = E[r v] + 1/2 E[v^2], v = <g_i, W_nuevo - W_cascada>.
Conjunto: todas las matrices que bajan en la muestra de ajuste, cambiadas a la vez; daño total y KL val.

Modelo: cascada del reparto cruces de cascade_cross (realización 0). Muestras: ajuste = calibración 0 a 23,
no vista = calibración 24 a 39. Control: KL val de la cascada igual a cascade_cross (0.1711) y recuantizar con a = 0
reproduce los pesos.

Uso (desde la raíz del repositorio):  python viab_ceiling.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch
from torch.func import functional_call, jvp

import pipeline
from pipeline import DEV, find_sublayers, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from cascade_fisher import kl_val, N_EVAL
from fisher_alloc import CFG, RESULTS, CKPT
from engine import BipartiteQuantEngine
from alloc_cross import run_tail
from provenance import GIT

SEED, SEQ, K = 42, 2048, 8
FIT, HELD = range(0, 24), range(24, 40)
FRACS = (1.0,)
STATE = CKPT / "viab_state.pt"
OUT = RESULTS / "viab_ceiling_b3.0_s42.json"
_orig_tube = pipeline.tube_compress


def cascade(dataloader, tokw, option_map):
    """Cascada del reparto cruces; guarda por matriz el estado del motor, los argumentos y el peso final."""
    model = get_opt("facebook/opt-125m")
    key_of = {id(lin): f"{i}.{n}" for i, layer in enumerate(model.model.decoder.layers)
              for n, lin in find_sublayers(layer).items()}
    st = {}

    def wrapper(eng, **kw):
        res = _orig_tube(eng, **kw)
        d = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in eng.__dict__.items() if k != "layer"}
        st[key_of[id(eng.layer)]] = {"eng": d, "kw": kw, "W": res["W_approx"].half().cpu(), "bits": res["bits"]}
        return res

    pipeline.tube_compress = wrapper
    set_seed(SEED)
    out = run_compression_mode(model, dataloader, DEV, nsamples=128, option_map=option_map, **dict(CFG, token_weights=tokw))
    pipeline.tube_compress = _orig_tube
    return model, st, out["avg_effective_bits"]


def requant(entry, target):
    eng = BipartiteQuantEngine.__new__(BipartiteQuantEngine)
    eng.__dict__ = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in entry["eng"].items()}
    eng.layer, eng.dev = None, DEV
    eng.W_orig = target.to(DEV).float()
    set_seed(SEED)
    res = _orig_tube(eng, **entry["kw"])
    return res["W_approx"].half().cpu(), res["bits"]


class Seq:
    """Una secuencia: estados capturados del original, etiquetas muestreadas y p."""

    def __init__(self, model, b, gen):
        layers = model.model.decoder.layers
        self.b = b
        self.hs, self.kws = {}, {}

        def grab(li):
            def pre(mod, args, kwargs):
                kw = {kk: (vv.detach() if torch.is_tensor(vv) else vv) for kk, vv in kwargs.items()}
                if args:
                    self.hs[li] = args[0].detach()
                else:
                    self.hs[li] = kw.pop("hidden_states")
                    args = (None,)
                self.kws[li] = (tuple(a.detach() if torch.is_tensor(a) else a for a in args), kw)
            return pre

        hd = [layers[li].register_forward_pre_hook(grab(li), with_kwargs=True) for li in range(len(layers))]
        with torch.no_grad():
            logits = model(b, use_cache=False).logits.float()[0]
        for h_ in hd:
            h_.remove()
        self.p = torch.softmax(logits, -1)
        self.y = torch.multinomial(self.p, K, replacement=True, generator=gen)

    def s(self, model, lin_of, k, E):
        """s_k(E) por (token, etiqueta), forma (T, K)."""
        li, name, lin = lin_of[k]
        W0 = lin.weight.detach()
        with torch.no_grad():
            _, dz = jvp(lambda Wt: run_tail(model, li, self.hs[li], self.kws, (name, Wt)).float(), (W0,), (E,))
        dz = dz[0]
        return dz.gather(1, self.y) - (self.p * dz).sum(1, keepdim=True)

    def grad(self, model, lin_of, k, w):
        """sum_{t,k} w_tk grad_{W} log p(y_tk) para la matriz k."""
        li, name, lin = lin_of[k]
        Wt = lin.weight.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            lp = torch.log_softmax(run_tail(model, li, self.hs[li], self.kws, (name, Wt)).float()[0], -1)
            loss = (lp.gather(1, self.y) * w).sum()
            g, = torch.autograd.grad(loss, Wt)
        return g


def main():
    t0 = time.time()
    src = json.loads((RESULTS / "cascade_cross_b3.0_s42.json").read_text())
    option_map = src["option_maps"]["cruces"]
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    orig = get_opt("facebook/opt-125m").to(DEV).eval()
    with torch.no_grad():
        ref_lp = [torch.log_softmax(orig(b).logits.float(), -1).half().cpu() for b in batches]
    del orig
    torch.cuda.empty_cache()

    if STATE.exists():
        S = torch.load(STATE, weights_only=False)
        print("estado leído de", STATE, flush=True)
    else:
        from token_weights import compute_token_weights
        with torch.enable_grad():
            tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
        qmodel, st, bits = cascade(dataloader, tokw, option_map)
        qmodel = qmodel.to(DEV).eval()
        with torch.no_grad():
            kl0 = kl_val(qmodel, ref_lp, batches)
        del qmodel
        torch.cuda.empty_cache()
        S = {"st": st, "bits": bits, "kl_val": kl0, "git": GIT}
        torch.save(S, STATE)
        print(f"cascada lista: bits {bits:.4f}, KL val {kl0:.4f} (cascade_cross 0.1711)  {time.time() - t0:.0f} s",
              flush=True)
    st = S["st"]
    keys = list(st)

    # Control: a = 0 reproduce el peso de la cascada
    ctrl = {}
    for k in (keys[0], "5.fc2", keys[-1]):
        Wr, _ = requant(st[k], st[k]["eng"]["W_orig"])
        ctrl[k] = float((Wr.float() - st[k]["W"].float()).abs().max())
    print("control a = 0:", ctrl, flush=True)

    model = get_opt("facebook/opt-125m").float().to(DEV).eval()
    model.config.use_cache = False
    lin_of = {f"{i}.{n}": (i, n, l) for i, layer in enumerate(model.model.decoder.layers)
              for n, l in find_sublayers(layer).items()}
    Eq = {k: st[k]["W"].float().to(DEV) - lin_of[k][2].weight.detach() for k in keys}
    cal = [b[0].to(DEV) for b in dataloader[:40]]

    def make(i):
        return Seq(model, cal[i], torch.Generator(device=DEV).manual_seed(SEED + 17 + i))

    n_tok = SEQ * K

    params = {n: q.detach() for n, q in model.named_parameters()}
    pname = {k: f"model.decoder.layers.{lin_of[k][0]}.{lin_of[k][1]}.weight" for k in keys}

    def r_of(sq, Es):
        """r = sum_j s_j con un solo jvp del modelo entero (todas las tangentes a la vez)."""
        tang = {n: torch.zeros_like(q) for n, q in params.items()}
        for k, E in Es.items():
            tang[pname[k]] = E
        with torch.no_grad():
            _, dz = jvp(lambda ps: functional_call(model, ps, (sq.b,), {"use_cache": False}).logits.float(),
                        (params,), (tang,))
        dz = dz[0]
        return dz.gather(1, sq.y) - (sq.p * dz).sum(1, keepdim=True)

    # Paso 1: r en todas las secuencias; B_i en las de ajuste
    R = []
    B = {k: torch.zeros_like(Eq[k]) for k in keys}
    for si in range(40):
        sq = make(si)
        r = r_of(sq, Eq)
        R.append(r)
        if si in FIT:
            for k in keys:
                sk = sq.s(model, lin_of, k, Eq[k])
                B[k] += sq.grad(model, lin_of, k, (r - sk)) / (len(FIT) * n_tok)
        del sq
        print(f"paso 1, secuencia {si + 1}/40  {time.time() - t0:.0f} s", flush=True)
    f_fit = 0.5 * float(sum((R[i] ** 2).sum() for i in FIT)) / (len(FIT) * n_tok)
    f_held = 0.5 * float(sum((R[i] ** 2).sum() for i in HELD)) / (len(HELD) * n_tok)
    print(f"daño total: ajuste {f_fit:.5f}, no vista {f_held:.5f}", flush=True)

    # Paso 2: dirección, curvatura exacta, a*
    D = {}
    for k in keys:
        Kh = st[k]["eng"]["H"].to(DEV).double()
        Kh += 0.01 * Kh.diagonal().mean() * torch.eye(Kh.shape[0], device=DEV, dtype=Kh.dtype)
        D[k] = -(B[k].double() @ torch.linalg.inv(Kh)).float()
    mom = {k: {"fit": [0.0, 0.0], "held": [0.0, 0.0]} for k in keys}
    for si in range(40):
        sq = make(si)
        part = "fit" if si in FIT else "held"
        for k in keys:
            u = sq.s(model, lin_of, k, D[k])
            mom[k][part][0] += float((R[si] * u).sum())
            mom[k][part][1] += float((u * u).sum())
        del sq
        print(f"paso 2, secuencia {si + 1}/40  {time.time() - t0:.0f} s", flush=True)
    per = {}
    for k in keys:
        c1f, c2f = (v / (len(FIT) * n_tok) for v in mom[k]["fit"])
        c1h, c2h = (v / (len(HELD) * n_tok) for v in mom[k]["held"])
        a = -c1f / c2f
        per[k] = {"alpha": a, "gain_cont_fit": a * c1f + 0.5 * a * a * c2f,
                  "gain_cont_held": a * c1h + 0.5 * a * a * c2h, "alpha_held": -c1h / c2h,
                  "D_rel": float(D[k].norm() / Eq[k].norm())}

    # Paso 3: cuantizado con a*
    newW = {}
    for k in keys:
        Wt = st[k]["eng"]["W_orig"]
        per[k]["bits_base"] = st[k]["bits"]
        for frac in FRACS:
            Wn, bn = requant(st[k], Wt + frac * per[k]["alpha"] * D[k].cpu())
            newW[(k, frac)] = Wn
            per[k][f"bits_{frac}"] = bn
    print(f"recuantizado  {time.time() - t0:.0f} s", flush=True)
    V = {kf: newW[kf].float().to(DEV) - st[kf[0]]["W"].float().to(DEV) for kf in newW}
    acc = {kf: {"fit": [0.0, 0.0], "held": [0.0, 0.0]} for kf in newW}
    for si in range(40):
        sq = make(si)
        part = "fit" if si in FIT else "held"
        for kf in newW:
            v = sq.s(model, lin_of, kf[0], V[kf])
            acc[kf][part][0] += float((R[si] * v).sum())
            acc[kf][part][1] += float((v * v).sum())
        del sq
        print(f"paso 3, secuencia {si + 1}/40  {time.time() - t0:.0f} s", flush=True)
    del V
    for (k, frac), a_ in acc.items():
        for part, n in (("fit", len(FIT)), ("held", len(HELD))):
            per[k][f"gain_q{frac}_{part}"] = (a_[part][0] + 0.5 * a_[part][1]) / (n * n_tok)

    # Conjunto: en cada matriz la mejor fracción en el ajuste, si baja
    pick = {}
    for k in keys:
        best = min(FRACS, key=lambda f: per[k][f"gain_q{f}_fit"])
        if per[k][f"gain_q{best}_fit"] < 0:
            pick[k] = best
    Ej = {k: (newW[(k, pick[k])].float().to(DEV) if k in pick else st[k]["W"].float().to(DEV))
          - lin_of[k][2].weight.detach() for k in keys}
    fj = {"fit": 0.0, "held": 0.0}
    for si in range(40):
        sq = make(si)
        fj["fit" if si in FIT else "held"] += 0.5 * float((r_of(sq, Ej) ** 2).sum())
        del sq
    fj = {"fit": fj["fit"] / (len(FIT) * n_tok), "held": fj["held"] / (len(HELD) * n_tok)}
    del model
    torch.cuda.empty_cache()
    qm = get_opt("facebook/opt-125m").to(DEV).eval()
    lin_of2 = {f"{i}.{n}": l for i, layer in enumerate(qm.model.decoder.layers) for n, l in find_sublayers(layer).items()}
    for k in keys:
        lin_of2[k].weight.data.copy_((newW[(k, pick[k])] if k in pick else st[k]["W"]).to(DEV))
    with torch.no_grad():
        kl_joint = kl_val(qm, ref_lp, batches)

    def tot(field):
        return sum(per[k][field] for k in keys)

    summary = {
        "kl_val_cascade": S["kl_val"], "bits_cascade": S["bits"], "f_fit": f_fit, "f_held": f_held,
        "alpha_median": float(torch.tensor([per[k]["alpha"] for k in keys]).median()),
        "sum_gain_cont_fit_rel": tot("gain_cont_fit") / f_fit, "sum_gain_cont_held_rel": tot("gain_cont_held") / f_held,
        "sum_gain_q1_fit_rel": tot("gain_q1.0_fit") / f_fit, "sum_gain_q1_held_rel": tot("gain_q1.0_held") / f_held,
        "n_pick": len(pick), "joint_f_fit_rel": fj["fit"] / f_fit - 1, "joint_f_held_rel": fj["held"] / f_held - 1,
        "kl_val_joint": kl_joint, "kl_val_joint_rel": kl_joint / S["kl_val"] - 1,
        "bits_joint_delta_max": max(abs(per[k][f"bits_{pick[k]}"] - per[k]["bits_base"]) for k in pick) if pick else 0.0,
    }
    print(json.dumps(summary, indent=1), flush=True)
    OUT.write_text(json.dumps({"git": GIT, "git_state": S["git"], "control_a0": ctrl, "summary": summary,
                               "pick": pick, "per_matrix": per, "seconds": time.time() - t0}, indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
