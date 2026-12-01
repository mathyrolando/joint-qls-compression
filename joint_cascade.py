#!/usr/bin/env python3
"""
ADMM conjunto para Q + L + S en cascada.

Pregunta: ¿calcular Q, L y S juntas en un solo ADMM, con la vara de Kronecker tr(A E H E^T), daña menos que el
tubo seguido de ADMM-H en H_w?

Brazos, OPT-125M, 3.0 bits (mapa K-FAC de rd_alloc.json, el de la referencia de fisher_alloc.py), semilla 42,
r = 16, rho = 0.25%, bloque en orden, H_w por token:
  ref         tubo + ADMM-H (la referencia de fisher_alloc.py)
  joint_hw    lo mismo y después ADMM conjunto (joint_admm.py) en H_w, desde ese punto, guardando el mejor
  joint_kfac  lo mismo con la vara de Kronecker (A y H de la muestra por token del original, 32 secuencias)
Los dos brazos conjuntos reciben la muestra por token (alt_fisher="token") para el diagnóstico de Fisher por matriz;
solo joint_kfac la usa para optimizar. Mismos bits en los tres.

Predicciones: joint_hw no mejora a ref (KL val entre −3% y +5%); joint_kfac baja la KL val entre 4 y 10% y la PPL val
entre 0.1 y 0.5; en v_proj joint_kfac sale peor por matriz en Fisher por token.
Regla: si joint_kfac baja la KL val 5% o más contra ref en las 3 realizaciones, pasa a ser el cuantizador.

Realización afuera, brazos adentro (k = 0 sin perturbar, k >= 1 perturba W en 1e-5, como fisher_alloc.py). Punto de
control por bloque en checkpoints/ y los brazos ya presentes en el JSON se saltean (--redo los recalcula).

Uso (desde la raíz del repositorio):  python joint_cascade.py [--k 3] [--arms ref joint_hw joint_kfac] [--tag x]
                   [--blocks 2]  (prueba corta: solo los primeros bloques comprimidos, sin evaluar)
"""
from __future__ import annotations
import argparse
import json
import statistics
from pathlib import Path

import torch

from pipeline import DEV, evaluate_ppl, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import TUBE, get_wikitext2_val
from cascade_fisher import kl_val
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
CKPT = Path(__file__).resolve().parent / "checkpoints"
SEED, BUDGET, N_EVAL = 42, 3.0, 16
BASE = dict(TUBE, quantizer="admm_h", grid="search", true_sequential=True)
ARM_CFGS = {
    "ref": dict(BASE),
    "joint_hw": dict(BASE, joint="hw", alt_fisher="token"),
    "joint_kfac": dict(BASE, joint="kfac", alt_fisher="token"),
}


def summarize(stats):
    """Por matriz: cuántas bajan su vara, la Fisher por token y el error en H_w frente al punto de partida."""
    out = {}
    js = [s for s in stats if "joint_f" in s]
    if not js:
        return out
    r_f = [s["joint_f"] / s["joint_f_init"] for s in js]
    r_e = [s["functional_error"] / s["joint_err_init"] for s in js]
    out["n"] = len(js)
    out["vara_better"] = sum(r < 1 for r in r_f)
    out["vara_ratio_median"] = statistics.median(r_f)
    out["herr_better"] = sum(r < 1 for r in r_e)
    out["herr_ratio_median"] = statistics.median(r_e)
    out["refreshed"] = sum(bool(s.get("joint_refreshed")) for s in js)
    out["support_kept_mean"] = statistics.mean(s["joint_support_kept"] for s in js)
    out["best_stage"] = {st: sum(s["joint_best_stage"] == st for s in js) for st in ("init", "joint", "polish")}
    fz = [s for s in js if "joint_fisher" in s]
    if fz:
        out["fisher_better"] = sum(s["joint_fisher"] < s["joint_fisher_init"] for s in fz)
        out["fisher_ratio_median"] = statistics.median(s["joint_fisher"] / s["joint_fisher_init"] for s in fz)
        by_kind = {}
        for s in fz:
            kind = s["layer_name"].split(".")[-1]
            by_kind.setdefault(kind, []).append(s["joint_fisher"] / s["joint_fisher_init"])
        out["fisher_ratio_median_by_kind"] = {kk: statistics.median(v) for kk, v in by_kind.items()}
        out["fisher_better_by_kind"] = {kk: sum(r < 1 for r in v) for kk, v in by_kind.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARM_CFGS), choices=list(ARM_CFGS))
    ap.add_argument("--k", type=int, default=3, help="realizaciones (k >= 1 perturba W en eps)")
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--tag", default="")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--blocks", type=int, default=0, help="prueba corta: comprime solo estos primeros bloques")
    args = ap.parse_args()
    out_path = RESULTS / f"joint_cascade_b{args.budget}_s{args.seed}{args.tag}.json"
    CKPT.mkdir(exist_ok=True)
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == args.budget)
    set_seed(args.seed)
    dataloader, testenc = get_wikitext2(nsamples=128, seed=args.seed, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=args.seed)

    if args.blocks:
        # Prueba corta: corta el modelo a los primeros bloques y no evalúa (para tiempos y para ver que corre)
        for arm in args.arms:
            set_seed(args.seed)
            model = get_opt("facebook/opt-125m")
            model.model.decoder.layers = model.model.decoder.layers[:args.blocks]
            cfg = dict(ARM_CFGS[arm], cross_seed=args.seed + 21)
            import time
            t0 = time.time()
            out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw, **cfg)
            print(arm, f"{time.time() - t0:.0f} s", json.dumps(summarize(out["layer_stats"])), flush=True)
            for s in out["layer_stats"]:
                print("  ", s["layer_idx"], s["layer_name"], {kk: s[kk] for kk in s if kk.startswith("joint")
                                                             or kk == "functional_error" or kk == "effective_bits"})
        return

    result = json.loads(out_path.read_text()) if out_path.exists() else {}
    result.update({"model": "facebook/opt-125m", "budget": args.budget, "seed": args.seed, "eps": args.eps,
                   "arm_cfgs": {a: ARM_CFGS[a] for a in ARM_CFGS}, "bit_map": bit_map})
    seqlen = 2048
    batches = [valenc.input_ids[:, i * seqlen:(i + 1) * seqlen].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        ref = get_opt("facebook/opt-125m").to(DEV).eval()
        ref_lp = [torch.log_softmax(ref(b).logits.float(), -1).half().cpu() for b in batches]
        del ref
        torch.cuda.empty_cache()
    arms = result.get("arms", {})
    for k, arm in [(k, a) for k in range(args.k) for a in args.arms]:
        name = arm if k == 0 else f"{arm}#k{k}"
        if name in arms and not args.redo:
            print("ya está, se saltea:", name, flush=True)
            continue
        set_seed(args.seed)
        model = get_opt("facebook/opt-125m")
        cfg = dict(ARM_CFGS[arm], cross_seed=args.seed + 21)
        kw = {"perturb": (args.eps, k)} if k > 0 else {}
        out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map, token_weights=tokw,
                                   checkpoint=str(CKPT / f"joint_cascade{args.tag}_{name.replace('#', '_')}.pt"),
                                   **kw, **cfg)
        model = model.to(DEV).eval()
        with torch.no_grad():
            arms[name] = {"git": GIT, "bits": out["avg_effective_bits"], "kl_val": kl_val(model, ref_lp, batches),
                          "ppl_val": evaluate_ppl(model, valenc, DEV), "ppl_test": evaluate_ppl(model, testenc, DEV),
                          "summary": summarize(out["layer_stats"]),
                          "per_matrix": [{kk: s[kk] for kk in s if kk.startswith("joint") or kk in (
                              "layer_idx", "layer_name", "functional_error", "effective_bits")}
                                         for s in out["layer_stats"]]}
        print(name, {kk: v for kk, v in arms[name].items() if kk != "per_matrix"}, flush=True)
        result["arms"] = arms
        out_path.write_text(json.dumps(result, indent=2))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
