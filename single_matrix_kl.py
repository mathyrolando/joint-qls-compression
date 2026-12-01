#!/usr/bin/env python3
"""
Daño real de cada matriz: se cuantiza UNA sola matriz (con el tubo, intervalo de ADMM-H o del tubo), el resto
queda sin comprimir, y se mide la KL(p_original || p_con_esa_matriz) por token en WikiText-2 validación.
Compara ese daño con el error funcional local de la misma matriz.

Bits por matriz: asignación K-FAC del presupuesto 3.0 (la de la corrida real). H del modelo sin comprimir
(calibración estándar, 128 secuencias, semilla 42), configuración del tubo de test_shift.TUBE.

Con --kfac además estima, para cada capa, el factor de salida de K-FAC G = E[g g^T] (g = gradiente de la pérdida
respecto de la salida de la capa, con etiquetas muestreadas del propio modelo: Fisher verdadera, que aproxima la
curvatura de la KL) y calcula el error de los dos lados tr(G E H E^T). Predicción de segundo orden de la KL por
token: tr(G E H_eng E^T) / 4 (H_eng = 2 E[x x^T], la normalización de engine.add_batch).

Con --exact calcula la forma cuadrática de la Fisher verdadera sin K-FAC, por secuencia: con g_t el gradiente
de la pérdida de la secuencia (etiquetas muestreadas del modelo) respecto de la salida de la capa en el token t,
s = sum_t g_t^T E x_t (el cambio de primer orden de la log-verosimilitud) y KL_pred = E[s^2] / (2 T) por token.
También KL_diag = E[sum_t (g_t^T E x_t)^2] / (2 T), que descarta los términos cruzados entre tokens.

Uso (desde la raíz del repositorio):
    python single_matrix_kl.py [--kfac] [--exact]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from pipeline import get_opt, find_sublayers, evaluate_ppl
from engine import BipartiteQuantEngine
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from tube import tube_compress
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
NSAMPLES, SEED, N_EVAL, BUDGET, N_FISHER = 128, 42, 16, 3.0, 64
TUBE = dict(rank=16, sparsity=0.0025, groupsize=256, l_bits=3, s_val_bits=4, s_index="rowcount",
            alpha_min=0.70, quantizer="admm_h")
GRIDS = ("search", "tube_refit")


def output_fisher(dataloader, dev) -> dict:
    """G = E[g g^T] por token para la salida de cada capa lineal (modelo float32, etiquetas muestreadas)."""
    model = get_opt("facebook/opt-125m").float().to(dev).eval()
    model.config.use_cache = False
    lins = {(i, n): l for i, b in enumerate(model.model.decoder.layers) for n, l in find_sublayers(b).items()}
    G = {k: torch.zeros(l.out_features, l.out_features, device=dev) for k, l in lins.items()}
    count = [0]

    def fwd_hook(key):
        def acc(g):
            g2 = g.reshape(-1, g.shape[-1]).float()
            G[key].add_(g2.t() @ g2)  # sin return: el hook no debe reemplazar el gradiente

        def f(mod, inp, out):
            out.register_hook(acc)
        return f

    hs = [l.register_forward_hook(fwd_hook(k)) for k, l in lins.items()]
    gen = torch.Generator(device=dev).manual_seed(SEED)
    for batch in dataloader[:N_FISHER]:
        ids = batch[0].to(dev)
        model.zero_grad(set_to_none=True)
        logits = model(ids).logits.float()
        with torch.no_grad():
            y = torch.multinomial(torch.softmax(logits.reshape(-1, logits.shape[-1]), -1), 1, generator=gen).flatten()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y, reduction="sum")
        loss.backward()
        count[0] += ids.numel()
    for h in hs:
        h.remove()
    out = {k: (v / count[0]).cpu() for k, v in G.items()}
    del model
    torch.cuda.empty_cache()
    return out


def exact_fisher(quant, dataloader, dev) -> dict:
    """Para cada (bloque, matriz, grilla): E[s^2]/(2T) y E[sum_t a_t^2]/(2T), a_t = g_t^T E x_t, s = sum_t a_t."""
    model = get_opt("facebook/opt-125m").float().to(dev).eval()
    model.config.use_cache = False
    lins = {(i, n): l for i, b in enumerate(model.model.decoder.layers) for n, l in find_sublayers(b).items()}
    E = {k: (q.to(dev).float() - lins[k[:2]].weight.data.half().float()) for k, q in quant.items()}
    xs, gs = {}, {}

    def fwd_hook(key):
        def acc(g):
            gs[key] = g.reshape(-1, g.shape[-1]).detach().float()

        def f(mod, inp, out):
            xs[key] = inp[0].reshape(-1, inp[0].shape[-1]).detach().float()
            out.register_hook(acc)
        return f

    hs = [l.register_forward_hook(fwd_hook(k)) for k, l in lins.items()]
    gen = torch.Generator(device=dev).manual_seed(SEED + 1)
    tot = {k: [0.0, 0.0, 0.0, 0.0, 0.0] for k in quant}
    diag = {k[:2]: [0.0, 0.0, 0.0, 0.0] for k in quant}  # tr(H) total, tr(H) top 1% tokens, sum g^2 total, sum g^2 top 1%
    n_tok = 0
    for batch in dataloader[:N_FISHER]:
        ids = batch[0].to(dev)
        model.zero_grad(set_to_none=True)
        logits = model(ids).logits.float()
        with torch.no_grad():
            y = torch.multinomial(torch.softmax(logits.reshape(-1, logits.shape[-1]), -1), 1, generator=gen).flatten()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y, reduction="sum")
        loss.backward()
        n_tok += ids.numel()
        with torch.no_grad():
            for key in diag:
                x2, g2 = xs[key].pow(2).sum(1), gs[key].pow(2).sum(1)
                top = x2 >= torch.quantile(x2, 0.99)
                d = diag[key]
                d[0] += float(x2.sum()); d[1] += float(x2[top].sum()); d[2] += float(g2.sum()); d[3] += float(g2[top].sum())
            for k in quant:
                x, g = xs[k[:2]], gs[k[:2]]
                ex = x @ E[k].t()                       # (E x_t) por token, T x m
                a = (g * ex).sum(1)                     # g_t^T E x_t
                t = tot[k]
                t[0] += float(a.sum()) ** 2
                t[1] += float((a * a).sum())
                t[2] += float((g.pow(2).sum(1) / g.shape[1] * ex.pow(2).sum(1)).sum())   # peso escalar ||g_t||^2/m
                t[3] += float((g.pow(2) * ex.pow(2)).sum())                             # peso por salida g_ti^2
                t[4] += float(ex.pow(2).sum())                                          # sin gradiente (funcional)
    for h in hs:
        h.remove()
    del model, E
    torch.cuda.empty_cache()
    return ({k: tuple(x / (2 * n_tok) for x in v) for k, v in tot.items()},
            {k: {"share_trH_top1pct_tokens": v[1] / v[0], "share_g2_top1pct_tokens": v[3] / v[2]} for k, v in diag.items()})


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kfac", action="store_true")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--tag", default="", help="sufijo del archivo de resultados")
    ap.add_argument("--tube-fisher", action="store_true",
                    help="además cuantiza cada matriz con el tubo de objetivo Fisher por token (tube_compress(fisher=...)), "
                         "grillas f_search y f_tube_refit")
    ap.add_argument("--tokw-H", action="store_true",
                    help="además cuantiza cada matriz con el tubo y ADMM-H usando H_w = sum_t ||g_t||^2 x_t x_t^T "
                         "(token_weights.compute_token_weights) en lugar de H: grillas w_search y w_tube_refit")
    ap.add_argument("--compose", action="store_true",
                    help="(con --exact) arma modelos enteros con las 72 matrices cuantizadas a la vez, eligiendo la grilla "
                         "de cada una por distintas reglas, y mide KL y PPL")
    args = ap.parse_args()
    global GRIDS
    fdata = None
    if args.tube_fisher:
        GRIDS = ("search", "tube_refit", "f_search", "f_tube_refit")
    if args.tokw_H:
        GRIDS = tuple(GRIDS) + ("w_search", "w_tube_refit")
    tokw = None
    out_path = RESULTS / ("single_matrix_kl" + ("_kfac" if args.kfac else "") + ("_exact" if args.exact else "") + args.tag + ".json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(SEED)
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    dataloader, _ = get_wikitext2(nsamples=NSAMPLES, seed=SEED, model="facebook/opt-125m")
    G = None
    if args.kfac:
        with torch.enable_grad():
            G = output_fisher(dataloader, dev)
        print("G estimada", flush=True)

    if args.tube_fisher:
        from token_weights import collect_fisher_data
        fdata = collect_fisher_data(dataloader, dev, seed=SEED + 2)
        print("datos de la Fisher por capa juntados", flush=True)

    if args.tokw_H:
        from token_weights import compute_token_weights
        with torch.enable_grad():
            tokw = compute_token_weights(dataloader, NSAMPLES, dev, seed=SEED + 3)
        print("pesos por token calculados", flush=True)

    # 1. Cuantizar cada matriz por separado con las dos grillas (H del modelo sin comprimir)
    model = get_opt("facebook/opt-125m").to(dev)
    model.config.use_cache = False
    layers = model.model.decoder.layers
    inps = torch.zeros((NSAMPLES, model.seqlen, model.config.hidden_size),
                       dtype=next(model.parameters()).dtype, device=dev)
    cache = {"i": 0, "mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kw):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["mask"] = kw["attention_mask"]
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader[:NSAMPLES]:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    mask = cache["mask"]

    quant, rows = {}, []
    for li, blk in enumerate(layers):
        subset = find_sublayers(blk)
        engines = {name: BipartiteQuantEngine(subset[name]) for name in subset}
        handles = [subset[n].register_forward_hook(
            (lambda name: lambda _, i, o: engines[name].add_batch(i[0].data, o.data))(n)) for n in subset]
        engines_w, cur_j = {}, {"j": 0}
        if tokw is not None:
            engines_w = {name: BipartiteQuantEngine(subset[name]) for name in subset}

            def add_w(name, li=li):
                def f(_, i, o):
                    wj = tokw[(li, name)][cur_j["j"]].to(i[0].device, i[0].dtype)
                    engines_w[name].add_batch(i[0].data * wj.sqrt().reshape(1, -1, 1), o.data)
                return f
            handles += [subset[n].register_forward_hook(add_w(n)) for n in subset]
        for j in range(NSAMPLES):
            cur_j["j"] = j
            blk(inps[j].unsqueeze(0), attention_mask=mask)
        for h in handles:
            h.remove()
        for name, eng in engines.items():
            wb = bit_map[f"{li}.{name}"]
            r = tube_compress(eng, wbits=wb, grid="search", compare_grids=("tube_refit",), return_grid_W=True, **TUBE)
            errs = dict(r["grid_errors"])
            for g in ("search", "tube_refit"):
                quant[(li, name, g)] = r["grid_W"][g].half().cpu()
            if fdata is not None:
                rf = tube_compress(eng, wbits=wb, grid="search", compare_grids=("tube_refit",), return_grid_W=True,
                                   fisher=fdata[(li, name)], **TUBE)
                for g in ("search", "tube_refit"):
                    quant[(li, name, f"f_{g}")] = rf["grid_W"][g].half().cpu()
                    errs[f"f_{g}"] = rf["grid_errors"][g]
            if engines_w:
                # Tubo y ADMM-H con H_w (pivotes, L, S y Q); el error funcional se informa con la H común
                rw = tube_compress(engines_w[name], wbits=wb, grid="search", compare_grids=("tube_refit",),
                                   return_grid_W=True, **TUBE)
                for g in ("search", "tube_refit"):
                    quant[(li, name, f"w_{g}")] = rw["grid_W"][g].half().cpu()
                    errs[f"w_{g}"] = eng.evaluate_functional_error(rw["grid_W"][g])
            rec = {"layer": li, "matrix": name, "wbits": wb, **{f"err_{g}": errs[g] for g in GRIDS}}
            if G is not None:
                Gl = G[(li, name)].to(dev)
                W0 = eng.W_orig.float()
                for g in GRIDS:
                    E = r["grid_W"][g].float() - W0
                    rec[f"kfac_{g}"] = float(((Gl @ E) * (E @ eng.H)).sum()) / 4
            rows.append(rec)
            print(li, name, wb, {g: round(errs[g], 4) for g in GRIDS}, flush=True)
        for j in range(NSAMPLES):
            inps[j] = blk(inps[j].unsqueeze(0), attention_mask=mask)[0]
        del engines, engines_w
    del inps, model
    torch.cuda.empty_cache()

    if args.exact:
        with torch.enable_grad():
            ex, tokdiag = exact_fisher(quant, dataloader, dev)
        for rec in rows:
            rec.update(tokdiag[(rec["layer"], rec["matrix"])])
            for g in GRIDS:
                (rec[f"exact_{g}"], rec[f"diag_{g}"], rec[f"tokw_{g}"], rec[f"roww_{g}"],
                 rec[f"func_{g}"]) = ex[(rec["layer"], rec["matrix"], g)]
        print("Fisher exacta calculada", flush=True)

    # 2. KL al reemplazar una sola matriz
    model = get_opt("facebook/opt-125m").to(dev).eval()
    model.config.use_cache = False
    ref_model = get_opt("facebook/opt-125m").to(dev).eval()
    lins = {(i, n): l for i, b in enumerate(model.model.decoder.layers) for n, l in find_sublayers(b).items()}
    val = get_wikitext2_val("facebook/opt-125m").input_ids
    batches = [val[:, i * model.seqlen:(i + 1) * model.seqlen].to(dev) for i in range(N_EVAL)]
    ref_lp = [torch.log_softmax(ref_model(b).logits.float(), -1).half().cpu() for b in batches]
    del ref_model
    torch.cuda.empty_cache()

    def kl() -> float:
        tot, cnt = 0.0, 0
        for b, lr in zip(batches, ref_lp):
            lr = lr.to(dev).float()
            lp = torch.log_softmax(model(b).logits.float(), -1)
            tot += float((lr.exp() * (lr - lp)).sum())
            cnt += b.numel()
        return tot / cnt

    for rec in rows:
        lin = lins[(rec["layer"], rec["matrix"])]
        orig = lin.weight.data.clone()
        for g in GRIDS:
            lin.weight.data.copy_(quant[(rec["layer"], rec["matrix"], g)].to(dev))
            rec[f"kl_{g}"] = kl()
        lin.weight.data.copy_(orig)
        print(rec["layer"], rec["matrix"], {g: f"{rec[f'kl_{g}']:.6f}" for g in GRIDS}, flush=True)

    composed = {}
    if args.compose:
        # Reglas de elección por matriz. "diag" y "func" usan solo la calibración; "oracle_kl" usa la KL de
        # validación de cada matriz sola (referencia, no es un método).
        rules = {"all_search": lambda r: "search", "all_refit": lambda r: "tube_refit",
                 "func": lambda r: "tube_refit" if r["err_tube_refit"] < r["err_search"] else "search",
                 "diag": lambda r: "tube_refit" if r["diag_tube_refit"] < r["diag_search"] else "search",
                 "oracle_kl": lambda r: "tube_refit" if r["kl_tube_refit"] < r["kl_search"] else "search"}
        _, testenc = get_wikitext2(nsamples=1, seed=SEED, model="facebook/opt-125m")
        valenc = get_wikitext2_val("facebook/opt-125m")
        origs = {k: l.weight.data.clone() for k, l in lins.items()}
        for name, rule in rules.items():
            choice = {(r["layer"], r["matrix"]): rule(r) for r in rows}
            for k, g in choice.items():
                lins[k].weight.data.copy_(quant[(k[0], k[1], g)].to(dev))
            composed[name] = {"n_refit": sum(g == "tube_refit" for g in choice.values()), "kl_val": kl(),
                              "ppl_val": evaluate_ppl(model, valenc, dev), "ppl_test": evaluate_ppl(model, testenc, dev)}
            print("compuesto", name, composed[name], flush=True)
            for k, w in origs.items():
                lins[k].weight.data.copy_(w)

    d_err = torch.tensor([r["err_tube_refit"] / r["err_search"] for r in rows]).log()
    d_kl = torch.tensor([r["kl_tube_refit"] / max(r["kl_search"], 1e-12) for r in rows]).log()
    summary = {
        "n": len(rows),
        "frac_refit_lower_err": float((d_err < 0).double().mean()),
        "frac_refit_lower_kl": float((d_kl < 0).double().mean()),
        "median_ratio_err": float(d_err.exp().median()),
        "median_ratio_kl": float(d_kl.exp().median()),
        "corr_log_ratio_err_vs_kl": float(torch.corrcoef(torch.stack([d_err, d_kl]))[0, 1]),
        "sum_kl_search": sum(r["kl_search"] for r in rows),
        "sum_kl_refit": sum(r["kl_tube_refit"] for r in rows),
        "corr_log_err_vs_log_kl_search": float(torch.corrcoef(torch.stack([
            torch.tensor([r["err_search"] for r in rows]).log(),
            torch.tensor([max(r["kl_search"], 1e-12) for r in rows]).log()]))[0, 1]),
    }
    if G is not None:
        lk = lambda key: torch.tensor([max(r[key], 1e-12) for r in rows]).log()
        d_kf = torch.tensor([r["kfac_tube_refit"] / max(r["kfac_search"], 1e-30) for r in rows]).log()
        summary["corr_log_kfac_vs_log_kl_search"] = float(torch.corrcoef(torch.stack([lk("kfac_search"), lk("kl_search")]))[0, 1])
        summary["corr_log_ratio_kfac_vs_kl"] = float(torch.corrcoef(torch.stack([d_kf, d_kl]))[0, 1])
        summary["frac_kfac_predicts_sign"] = float(((d_kf < 0) == (d_kl < 0)).double().mean())
        summary["frac_err_predicts_sign"] = float(((d_err < 0) == (d_kl < 0)).double().mean())
        summary["median_kfac_pred_over_kl"] = float(torch.tensor([r["kfac_search"] / max(r["kl_search"], 1e-12)
                                                                  for r in rows]).median())
    if args.exact:
        for key in ("exact", "diag", "tokw", "roww", "func"):
            lk = lambda k: torch.tensor([max(r[k], 1e-12) for r in rows]).log()
            d_x = torch.tensor([r[f"{key}_tube_refit"] / max(r[f"{key}_search"], 1e-30) for r in rows]).log()
            summary[f"corr_log_{key}_vs_log_kl_search"] = float(torch.corrcoef(torch.stack([lk(f"{key}_search"), lk("kl_search")]))[0, 1])
            summary[f"corr_log_ratio_{key}_vs_kl"] = float(torch.corrcoef(torch.stack([d_x, d_kl]))[0, 1])
            summary[f"frac_{key}_predicts_sign"] = float(((d_x < 0) == (d_kl < 0)).double().mean())
            summary[f"median_{key}_pred_over_kl"] = float(torch.tensor([r[f"{key}_search"] / max(r["kl_search"], 1e-12)
                                                                        for r in rows]).median())
    if args.tube_fisher or args.tokw_H:
        for g in [g for g in GRIDS if g.startswith(("f_", "w_"))]:
            for base in ("search", "tube_refit"):
                rk = torch.tensor([r[f"kl_{g}"] / max(r[f"kl_{base}"], 1e-12) for r in rows])
                summary[f"median_kl_{g}_over_{base}"] = float(rk.median())
                summary[f"frac_kl_{g}_lt_{base}"] = float((rk < 1).double().mean())
            summary[f"sum_kl_{g}"] = sum(r[f"kl_{g}"] for r in rows)
    out_path.write_text(json.dumps({"model": "facebook/opt-125m", "budget": BUDGET, "nsamples": NSAMPLES,
                               "n_eval_seqs": N_EVAL, "eval": "WikiText-2 validación", "tube": TUBE,
                               "summary": summary, "composed": composed, "per_matrix": rows, "kfac": args.kfac,
                                    "n_fisher_seqs": N_FISHER if (args.kfac or args.exact) else 0, "exact": args.exact, "git": GIT}, indent=2))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
