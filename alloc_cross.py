#!/usr/bin/env python3
"""
Reparto con cruces, paso 2 (2026-11-23). Versiones de alloc_cross_save.py.

1. Para cada versión v (matriz m, opción o), con N_CAL secuencias de calibración, s_v = (e_y - p)^T J E_v en K
   etiquetas muestreadas del original, como en diag_select.py. La derivada direccional se calcula desde el bloque de
   la matriz (las activaciones hasta ahí no dependen de E_v); control contra el jvp del modelo entero en la primera
   secuencia. G = S S^T / (T K) y el daño de segundo orden de un reparto c es GN(c) = 1/2 sum_{a,b in c} G[a, b].
2. Repartos, todos con el promedio de bits de la referencia (contabilidad unificada, pesado por parámetros):
     ref        opción base en todas (tubo uniforme)
     curvas     el reparto fisher_exact_g de fisher_alloc (Fisher de las curvas, 32 secuencias), si cae en las versiones
     propio     mochila (lagrangiano + sobrante, fisher_alloc.solve) con el término propio 1/2 G[v, v]
     propio_ls  búsqueda local desde propio con el término propio solo (control de la búsqueda)
     cruces     búsqueda local desde propio con GN completo (cruces incluidos)
   Búsqueda local: cambios de una matriz o de dos a la vez que respetan el presupuesto, el que más baja, hasta que
   ninguno baje.
3. KL val en las 16 ventanas con los pesos fijos (sin recascada).

Uso (desde la raíz del repositorio):  python alloc_cross.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch
from torch.func import functional_call, jvp

from pipeline import DEV, find_sublayers, get_opt
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from fisher_alloc import solve
from provenance import GIT

LAB = Path(__file__).resolve().parent
VERS = LAB / "checkpoints" / "alloc_cross_versions.pt"
ALLOC = LAB / "results" / "fisher_alloc_b3.0_s42_g.json"
OUT = LAB / "results" / "alloc_cross_b3.0_s42.json"
SEED, N_CAL, N_EVAL, SEQ, K = 42, 8, 16, 2048, 8


def run_tail(model, b, h, kws, sub=None):
    """Logits desde la entrada del bloque b; sub = (nombre, W) reemplaza un peso del bloque b."""
    layers = model.model.decoder.layers
    dec = model.model.decoder
    for li in range(b, len(layers)):
        args, kw = kws[li]
        if li == b and sub is not None:
            o = functional_call(layers[li], {f"{sub[0]}.weight": sub[1]}, (h,) + args[1:], kw)
        else:
            o = layers[li](h, *args[1:], **kw)
        h = o[0] if isinstance(o, tuple) else o
    if dec.final_layer_norm is not None:
        h = dec.final_layer_norm(h)
    if dec.project_out is not None:
        h = dec.project_out(h)
    return model.lm_head(h)


def local_search(G, mat_of, cur, cost_bits, slack, full):
    """cur: índice de versión por matriz. Minimiza 1/2 sum G sobre la selección (full) o 1/2 sum diag (no full)."""
    N = G.shape[0]
    cur = list(cur)
    diag = G.diagonal()
    mat_of_t = torch.tensor(mat_of)
    it = 0
    while True:
        it += 1
        c = torch.tensor(cur)
        curv = c[mat_of_t]  # versión actual de la matriz de cada candidato
        if full:
            u = G[:, c].sum(1)
            d1 = 0.5 * (diag - diag[curv]) + (u - G[torch.arange(N), curv]) - (u[curv] - diag[curv])
        else:
            d1 = 0.5 * (diag - diag[curv])
        db = cost_bits - cost_bits[curv]
        is_cur = torch.arange(N) == curv
        ok1 = (~is_cur) & (db <= slack + 1e-12)
        best1 = torch.where(ok1, d1, torch.full_like(d1, float("inf")))
        i1 = int(best1.argmin())
        v1 = float(best1[i1])
        D = d1[:, None] + d1[None, :]
        if full:
            Gc = G[:, curv]
            D = D + G - Gc - Gc.T + G[curv][:, curv]
        same = mat_of_t[:, None] == mat_of_t[None, :]
        okp = (~is_cur)[:, None] & (~is_cur)[None, :] & (~same) & ((db[:, None] + db[None, :]) <= slack + 1e-12)
        D = torch.where(okp, D, torch.full_like(D, float("inf")))
        ip = int(D.argmin())
        vp = float(D.view(-1)[ip])
        if min(v1, vp) >= -1e-12:
            return cur, it
        if v1 <= vp:
            slack -= float(db[i1])
            cur[mat_of[i1]] = i1
        else:
            a, b_ = divmod(ip, N)
            slack -= float(db[a] + db[b_])
            cur[mat_of[a]] = a
            cur[mat_of[b_]] = b_


def main():
    t0 = time.time()
    saved = torch.load(VERS, weights_only=False)
    vers = saved["versions"]
    p = saved["p"]
    P = sum(p.values())
    keys = list(vers)
    flat, mat_of, tags = [], [], []
    for mi, k in enumerate(keys):
        for tg, v in vers[k]["opts"].items():
            flat.append((k, tg, v))
            mat_of.append(mi)
            tags.append(tg)
    N = len(flat)
    print("versiones:", N, flush=True)

    model = get_opt("facebook/opt-125m").float().to(DEV).eval()
    model.config.use_cache = False
    layers = model.model.decoder.layers
    lin_of = {}
    for i, layer in enumerate(layers):
        for name, lin in find_sublayers(layer).items():
            lin_of[f"{i}.{name}"] = (i, name, lin)

    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    cal = [b[0].to(DEV) for b in dataloader[:N_CAL]]
    gen = torch.Generator(device=DEV).manual_seed(SEED + 7)
    S = torch.zeros(N, N_CAL * SEQ * K)
    control = []
    params = {n: q.detach() for n, q in model.named_parameters()}
    with torch.no_grad():
        for bi, b in enumerate(cal):
            kws = {}
            hs = {}

            def grab(li):
                def pre(mod, args, kwargs):
                    kw = {kk: (vv.detach() if torch.is_tensor(vv) else vv) for kk, vv in kwargs.items()}
                    if args:
                        hs[li] = args[0].detach()
                    else:
                        hs[li] = kw.pop("hidden_states")
                        args = (None,)
                    kws[li] = (tuple(a.detach() if torch.is_tensor(a) else a for a in args), kw)
                return pre

            hd = [layers[li].register_forward_pre_hook(grab(li), with_kwargs=True) for li in range(len(layers))]
            logits = model(b, use_cache=False).logits.float()[0]
            for h_ in hd:
                h_.remove()
            pr = torch.softmax(logits, -1)
            y = torch.multinomial(pr, K, replacement=True, generator=gen)
            lt = run_tail(model, 0, hs[0], kws)[0].float()
            if bi == 0:
                control.append({"tail_vs_full_logits": float((lt - logits).abs().max())})
                print("control cola desde el bloque 0:", control[-1], flush=True)
                assert control[-1]["tail_vs_full_logits"] < 1e-2
            del logits, lt
            for vi, (k, tg, v) in enumerate(flat):
                li, name, lin = lin_of[k]
                W0 = lin.weight.detach()
                E = v["W"].to(DEV).float() - W0
                _, dz = jvp(lambda Wt: run_tail(model, li, hs[li], kws, (name, Wt)).float(), (W0,), (E,))
                dz = dz[0]
                if bi == 0 and vi % 200 == 0:
                    pn = f"model.decoder.layers.{li}.{name}.weight"
                    tang = {n: torch.zeros_like(q) for n, q in params.items()}
                    tang[pn] = E
                    _, dzf = jvp(lambda ps: functional_call(model, ps, (b,), {"use_cache": False}).logits.float(),
                                 (params,), (tang,))
                    rel = float((dz - dzf[0]).norm() / dzf[0].norm())
                    control.append({"key": k, "rel_err_tail_jvp": rel})
                    print("control jvp", k, rel, flush=True)
                    assert rel < 1e-3, rel
                    del dzf, tang
                s = dz.gather(1, y) - (pr * dz).sum(1, keepdim=True)
                S[vi, bi * SEQ * K:(bi + 1) * SEQ * K] = s.reshape(-1).cpu()
                del dz, s, E
            del pr, hs, kws
            print(f"calibración {bi + 1}/{N_CAL}  {time.time() - t0:.0f} s", flush=True)
    G = (S.double() @ S.double().T) / S.shape[1]
    del S
    torch.save({"G": G, "flat": [(k, tg) for k, tg, _ in flat], "git": GIT}, LAB / "checkpoints" / "alloc_cross_G.pt")

    # Repartos
    cost_bits = torch.tensor([p[k] * v["bits"] / P for k, _, v in flat], dtype=torch.float64)
    idx_of = {(k, tg): i for i, (k, tg, _) in enumerate(flat)}
    ref = [idx_of[(k, vers[k]["base"])] for k in keys]
    budget = float(sum(cost_bits[i] for i in ref))

    def bits_of(c):
        return float(sum(cost_bits[i] for i in c))

    def gn(c):
        i = torch.tensor(c)
        return 0.5 * float(G[i][:, i].sum())

    def gn_own(c):
        return 0.5 * float(sum(G[i, i] for i in c))

    mats = {k: {"p": p[k], "options": [{"wbits": tg[0], "r": tg[1], "sparsity": tg[2], "g": tg[3],
                                        "bits": vers[k]["opts"][tg]["bits"], "own": 0.5 * float(G[idx_of[(k, tg)]] [idx_of[(k, tg)]]),
                                        "tag": tg} for tg in vers[k]["opts"]]} for k in keys}
    ch = solve(mats, budget, "own", lambda o: True)
    propio = [idx_of[(k, ch[k]["tag"])] for k in keys]
    choices = {"ref": ref, "propio": propio}
    om = json.loads(ALLOC.read_text())["option_maps"]["fisher_exact_g"]
    try:
        choices["curvas"] = [idx_of[(k, (om[k]["wbits"], om[k]["r"], float(om[k]["sparsity"]), om[k]["g"]))]
                             for k in keys]
    except KeyError as e:
        print("curvas no cae en las versiones:", e, flush=True)
    ls_own, it_own = local_search(G, mat_of, propio, cost_bits, budget - bits_of(propio), full=False)
    ls_full, it_full = local_search(G, mat_of, propio, cost_bits, budget - bits_of(propio), full=True)
    choices["propio_ls"] = ls_own
    choices["cruces"] = ls_full
    summary = {}
    for n, c in choices.items():
        summary[n] = {"bits": bits_of(c), "gn_cal": gn(c), "gn_own": gn_own(c), "gn_cross": gn(c) - gn_own(c),
                      "n_L": sum(1 for i in c if tags[i][1] > 0), "n_S": sum(1 for i in c if tags[i][2] > 0),
                      "n_changed_vs_propio": sum(1 for a, b_ in zip(c, propio) if a != b_)}
        print(n, summary[n], flush=True)

    # KL val con pesos fijos, modelo fp16
    del model, params
    torch.cuda.empty_cache()
    model = get_opt("facebook/opt-125m").to(DEV).eval()
    lins = {k: lin_of_k for k, lin_of_k in ((f"{i}.{n}", l) for i, layer in enumerate(model.model.decoder.layers)
                                             for n, l in find_sublayers(layer).items())}
    W0 = {k: lins[k].weight.data.clone() for k in keys}
    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        refl = [torch.log_softmax(model(b).logits.float(), -1).half().cpu() for b in batches]
        ntok = sum(b.numel() for b in batches)
        for n, c in choices.items():
            for i in c:
                k, tg, v = flat[i]
                lins[k].weight.data.copy_(v["W"].to(DEV))
            tot = 0.0
            for b, lr in zip(batches, refl):
                lr = lr.to(DEV).float()
                lp = torch.log_softmax(model(b).logits.float(), -1)
                tot += float((lr.exp() * (lr - lp)).sum())
            summary[n]["kl_val"] = tot / ntok
            print("KL val", n, summary[n]["kl_val"], flush=True)
            for k in keys:
                lins[k].weight.data.copy_(W0[k])
    for n in summary:
        summary[n]["kl_vs_ref"] = summary[n]["kl_val"] / summary["ref"]["kl_val"] - 1
        summary[n]["kl_vs_propio"] = summary[n]["kl_val"] / summary["propio"]["kl_val"] - 1
    OUT.write_text(json.dumps({
        "git": GIT, "git_versions": saved["git"], "n_versions": N, "n_cal": N_CAL, "samples_per_token": K,
        "budget_bits": budget, "control": control, "summary": summary,
        "search_iters": {"propio_ls": it_own, "cruces": it_full},
        "choices": {n: {keys[mat_of[i]]: list(tags[i]) for i in c} for n, c in choices.items()},
        "seconds": time.time() - t0}, indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
