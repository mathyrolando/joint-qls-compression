#!/usr/bin/env python3
"""
¿La Fisher por token explica también lo que pasa en la cascada?

Para cada brazo (intervalo de ADMM-H "search" e intervalo del tubo "tube_refit"), comprime OPT-125M en cascada
como en la corrida real (tubo, bits K-FAC del presupuesto 3.0, semilla 42), mide KL y PPL del modelo resultante
y, con las matrices finales, calcula sobre el modelo original (float32, calibración, etiquetas muestreadas):
  a_{l,t} = g_{l,t}^T E_l x_{l,t}   (E_l = matriz final - original de la capa l, en el token t)
  por capa:         sum_t a_{l,t}^2 / (2T)
  sin cruces:       sum_l sum_t a_{l,t}^2 / (2T)
  con cruces entre capas en cada token: sum_t (sum_l a_{l,t})^2 / (2T)
Es la expansión de segundo orden de la KL alrededor del modelo original (sin términos entre tokens).

Con --arms se eligen otros brazos (ARM_CFGS): tube_tokw y q_g128_tokw usan H_w = sum_t ||g_t||^2 x_t x_t^T
(token_weights.compute_token_weights) en lugar de H; q_g128 es Q sola con grupo 128 (mismos bits que el tubo).

Uso (desde la raíz del repositorio):
    python cascade_fisher.py [--arms search tube_tokw q_g128 q_g128_tokw --tag _tokw] [--seed 0] [--budget 3.5]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch

from pipeline import DEV, evaluate_ppl, get_opt, find_sublayers, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import TUBE, get_wikitext2_val
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "cascade_fisher.json"
SEED, BUDGET, N_FISHER, N_EVAL = 42, 3.0, 64, 16
ARMS = ("search", "tube_refit")
ARM_CFGS = {
    "search": dict(TUBE, quantizer="admm_h", grid="search"),
    "tube_refit": dict(TUBE, quantizer="admm_h", grid="tube_refit"),
    "tube_tokw": dict(TUBE, quantizer="admm_h", grid="search", tokw=True),
    "q_g128": dict(mode="q_bitmap", groupsize=128, quantizer="admm_h"),
    "q_g128_tokw": dict(mode="q_bitmap", groupsize=128, quantizer="admm_h", tokw=True),
    # Calibración contra el original (shift_gamma=1: cada capa apunta a W x con la entrada comprimida x̂)
    "tube_tokw_cal": dict(TUBE, quantizer="admm_h", grid="search", tokw=True, shift_gamma=1.0),
    "q_g128_tokw_cal": dict(mode="q_bitmap", groupsize=128, quantizer="admm_h", tokw=True, shift_gamma=1.0),
    # Intervalo del tubo recalculado (la pregunta original) con H_w, sin y con calibración
    "tube_tokw_refit": dict(TUBE, quantizer="admm_h", grid="tube_refit", tokw=True),
    "tube_tokw_refit_cal": dict(TUBE, quantizer="admm_h", grid="tube_refit", tokw=True, shift_gamma=1.0),
    # Bloque en orden (true_sequential): cada grupo de matrices ve las entradas con los grupos anteriores comprimidos
    "tube_tokw_seq": dict(TUBE, quantizer="admm_h", grid="search", tokw=True, true_sequential=True),
    "tube_tokw_seq_cal": dict(TUBE, quantizer="admm_h", grid="search", tokw=True, true_sequential=True,
                              shift_gamma=1.0),
    "q_g128_tokw_seq": dict(mode="q_bitmap", groupsize=128, quantizer="admm_h", tokw=True, true_sequential=True),
    "q_g128_tokw_seq_cal": dict(mode="q_bitmap", groupsize=128, quantizer="admm_h", tokw=True, true_sequential=True,
                                shift_gamma=1.0),
    "tube_tokw_refit_seq": dict(TUBE, quantizer="admm_h", grid="tube_refit", tokw=True, true_sequential=True),
    "tube_tokw_refit_seq_cal": dict(TUBE, quantizer="admm_h", grid="tube_refit", tokw=True, true_sequential=True,
                                    shift_gamma=1.0),
    # Término entre capas 2<E, B> en el objetivo del tubo (paso 6), sin inversiones
    "tube_tokw_seq_x": dict(TUBE, quantizer="admm_h", grid="search", tokw=True, true_sequential=True,
                            cross_layer=True, cross_seed=SEED + 21),
    "tube_tokw_refit_seq_x": dict(TUBE, quantizer="admm_h", grid="tube_refit", tokw=True, true_sequential=True,
                                  cross_layer=True, cross_seed=SEED + 21),
    # Alternancia con el cuantizador adentro (alternate.py): escala y cero, L, S por mínimos cuadrados en H_w y K por
    # ADMM-H con la grilla dada, desde el resultado del tubo. Mismos bits.
    "tube_tokw_seq_alt1": dict(TUBE, quantizer="admm_h", grid="search", tokw=True, true_sequential=True, alt_rounds=1),
    "tube_tokw_seq_alt3": dict(TUBE, quantizer="admm_h", grid="search", tokw=True, true_sequential=True, alt_rounds=3),
    # Alternancia con Fisher por token en escala y S (muestra de cross_nseq secuencias del modelo original):
    # "token" sin cruces (A_t = 0), "cross" con el daño acumulado A_t de las capas ya comprimidas.
    "tube_tokw_seq_alt3f": dict(TUBE, quantizer="admm_h", grid="search", tokw=True, true_sequential=True, alt_rounds=3,
                                alt_fisher="token", cross_seed=SEED + 21),
    "tube_tokw_seq_alt3x": dict(TUBE, quantizer="admm_h", grid="search", tokw=True, true_sequential=True, alt_rounds=3,
                                alt_fisher="cross", cross_seed=SEED + 21),
}


@torch.no_grad()
def kl_val(model, ref_lp, batches) -> float:
    tot, cnt = 0.0, 0
    for b, lr in zip(batches, ref_lp):
        lr = lr.to(DEV).float()
        lp = torch.log_softmax(model(b).logits.float(), -1)
        tot += float((lr.exp() * (lr - lp)).sum())
        cnt += b.numel()
    return tot / cnt


def main():
    global ARMS, SEED, BUDGET
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARM_CFGS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=SEED, help="semilla de calibración, cuantizador y muestra Fisher")
    ap.add_argument("--budget", type=float, default=BUDGET, help="presupuesto de bits del mapa K-FAC (rd_alloc.json)")
    ap.add_argument("--decompose", action="store_true",
                    help="separa el error de cada capa en la componente paralela a W por fila (encogimiento: "
                         "E_par = c_i W_i, c_i = sum_t (e_i^T x)(w_i^T x) / sum_t (w_i^T x)^2) y el resto, y da el daño "
                         "previsto de cada parte con y sin cruces entre capas")
    args = ap.parse_args()
    SEED, BUDGET = args.seed, args.budget
    for cfg in ARM_CFGS.values():
        if "cross_seed" in cfg:
            cfg["cross_seed"] = SEED + 21
    ARMS = tuple(args.arms)
    out_path = RESULTS / f"cascade_fisher{args.tag}.json"
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    set_seed(SEED)
    dataloader, testenc = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    seqlen = 2048
    batches = [valenc.input_ids[:, i * seqlen:(i + 1) * seqlen].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        ref = get_opt("facebook/opt-125m").to(DEV).eval()
        ref_lp = [torch.log_softmax(ref(b).logits.float(), -1).half().cpu() for b in batches]
        W0 = {(i, n): l.weight.data.clone() for i, b in enumerate(ref.model.decoder.layers)
              for n, l in find_sublayers(b).items()}
        del ref
        torch.cuda.empty_cache()

    arms = {}
    finals = {}
    tokw = None
    for arm in ARMS:
        cfg = dict(ARM_CFGS[arm], bit_map=bit_map)
        if cfg.pop("tokw", False):
            if tokw is None:
                from token_weights import compute_token_weights
                with torch.enable_grad():
                    tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
            cfg["token_weights"] = tokw
        set_seed(SEED)
        model = get_opt("facebook/opt-125m")
        out = run_compression_mode(model, dataloader, DEV, nsamples=128, **cfg)
        model = model.to(DEV).eval()
        with torch.no_grad():
            finals[arm] = {(i, n): l.weight.data.clone() for i, b in enumerate(model.model.decoder.layers)
                           for n, l in find_sublayers(b).items()}
            arms[arm] = {"bits": out["avg_effective_bits"], "kl_val": kl_val(model, ref_lp, batches),
                         "ppl_val": evaluate_ppl(model, valenc, DEV), "ppl_test": evaluate_ppl(model, testenc, DEV),
                         "func_err": {f"{s['layer_idx']}.{s['layer_name']}": s["functional_error"]
                                      for s in out["layer_stats"]}}
        print(arm, {k: v for k, v in arms[arm].items() if k != "func_err"}, flush=True)
        del model
        torch.cuda.empty_cache()

    # Fisher por token sobre el modelo original
    model = get_opt("facebook/opt-125m").float().to(DEV).eval()
    model.config.use_cache = False
    lins = {(i, n): l for i, b in enumerate(model.model.decoder.layers) for n, l in find_sublayers(b).items()}
    E = {arm: {k: (finals[arm][k].float() - W0[k].float()) for k in lins} for arm in ARMS}
    xs, gs = {}, {}

    def fwd_hook(key):
        def acc(g):
            gs[key] = g.reshape(-1, g.shape[-1]).detach().float()

        def f(mod, inp, out):
            xs[key] = inp[0].reshape(-1, inp[0].shape[-1]).detach().float()
            out.register_hook(acc)
        return f

    if args.decompose:
        # Coeficiente de encogimiento por fila, con las entradas del modelo original sobre las mismas secuencias
        num = {arm: {k: torch.zeros(l.out_features, device=DEV) for k, l in lins.items()} for arm in ARMS}
        den = {k: torch.zeros(l.out_features, device=DEV) for k, l in lins.items()}
        xs0 = {}
        h0 = [l.register_forward_hook((lambda k: lambda m, i, o: xs0.__setitem__(k, i[0].reshape(-1, i[0].shape[-1])
                                                                                  .float()))(k)) for k, l in lins.items()]
        with torch.no_grad():
            for batch in dataloader[:N_FISHER]:
                model(batch[0].to(DEV))
                for k in lins:
                    wx = xs0[k] @ W0[k].float().t()
                    den[k] += wx.pow(2).sum(0)
                    for arm in ARMS:
                        num[arm][k] += ((xs0[k] @ E[arm][k].t()) * wx).sum(0)
        for h in h0:
            h.remove()
        del xs0
        Epar = {arm: {k: (num[arm][k] / den[k].clamp(min=1e-30)).unsqueeze(1) * W0[k].float() for k in lins}
                for arm in ARMS}
        shrink = {arm: {f"{k[0]}.{k[1]}": float((num[arm][k] / den[k].clamp(min=1e-30)).mean()) for k in lins}
                  for arm in ARMS}
        dec = {arm: {"par_layer": 0.0, "perp_layer": 0.0, "par_cross": 0.0, "perp_cross": 0.0, "mixed_cross": 0.0}
               for arm in ARMS}

    hs = [l.register_forward_hook(fwd_hook(k)) for k, l in lins.items()]
    gen = torch.Generator(device=DEV).manual_seed(SEED + 1)
    per_layer = {arm: {k: 0.0 for k in lins} for arm in ARMS}
    cross = {arm: 0.0 for arm in ARMS}
    per_block_cross = {arm: [0.0] * 12 for arm in ARMS}
    n_tok = 0
    for batch in dataloader[:N_FISHER]:
        ids = batch[0].to(DEV)
        model.zero_grad(set_to_none=True)
        logits = model(ids).logits.float()
        logits = logits.reshape(-1, logits.shape[-1])
        with torch.no_grad():
            y = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).flatten()
        torch.nn.functional.cross_entropy(logits, y, reduction="sum").backward()
        n_tok += ids.numel()
        with torch.no_grad():
            for arm in ARMS:
                A = torch.zeros(ids.numel(), device=DEV)
                Ab = [torch.zeros(ids.numel(), device=DEV) for _ in range(12)]
                for k in lins:
                    a = (gs[k] * (xs[k] @ E[arm][k].t())).sum(1)
                    per_layer[arm][k] += float((a * a).sum())
                    A += a
                    Ab[k[0]] += a
                cross[arm] += float((A * A).sum())
                if args.decompose:
                    Ap = torch.zeros(ids.numel(), device=DEV)
                    for k in lins:
                        ap_ = (gs[k] * (xs[k] @ Epar[arm][k].t())).sum(1)
                        a_ = (gs[k] * (xs[k] @ E[arm][k].t())).sum(1)
                        dec[arm]["par_layer"] += float((ap_ * ap_).sum())
                        dec[arm]["perp_layer"] += float(((a_ - ap_) ** 2).sum())
                        Ap += ap_
                    Aq = A - Ap
                    dec[arm]["par_cross"] += float((Ap * Ap).sum())
                    dec[arm]["perp_cross"] += float((Aq * Aq).sum())
                    dec[arm]["mixed_cross"] += float((2 * Ap * Aq).sum())
                for i in range(12):
                    per_block_cross[arm][i] += float((Ab[i] * Ab[i]).sum())
    for h in hs:
        h.remove()

    for arm in ARMS:
        pl = {f"{k[0]}.{k[1]}": v / (2 * n_tok) for k, v in per_layer[arm].items()}
        arms[arm]["fisher_per_layer"] = pl
        arms[arm]["pred_no_cross"] = sum(pl.values())
        arms[arm]["pred_cross_layers"] = cross[arm] / (2 * n_tok)
        arms[arm]["pred_per_block_cross"] = [v / (2 * n_tok) for v in per_block_cross[arm]]
        if args.decompose:
            arms[arm]["decompose"] = {k: v / (2 * n_tok) for k, v in dec[arm].items()}
            arms[arm]["shrink_coef_mean_per_layer"] = shrink[arm]
            print(arm, "descomposición", arms[arm]["decompose"], flush=True)
        print(arm, {k: arms[arm][k] for k in ("kl_val", "ppl_val", "ppl_test", "pred_no_cross", "pred_cross_layers")},
              flush=True)
    out_path.write_text(json.dumps({"model": "facebook/opt-125m", "budget": BUDGET, "seed": SEED, "n_fisher_seqs": N_FISHER,
                                    "n_eval_seqs": N_EVAL, "tube": TUBE, "arm_cfgs": {a: {k: v for k, v in ARM_CFGS[a].items()}
                                                                                  for a in ARMS},
                                    "arms": arms, "git": GIT}, indent=2))


if __name__ == "__main__":
    main()
