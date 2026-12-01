#!/usr/bin/env python3
"""
Reparto de (b, r, rho) por matriz con la Fisher estructurada como vara, incluida la opción Q sola (L = S = 0).

La pregunta de la tesis planteada de frente: a igual bits, ¿conviene gastar en L y S o en más bits de Q, y en qué
matrices?  Hasta ahora el reparto usaba alpha_l * err_l con err_l en H (o H_w), que es una cota que infla el daño
~m veces de forma no uniforme (kfac_check.py).  Acá el costo de cada opción es tr(A E H E^T), A = E[g g^T] y
H = E[x x^T] del modelo original (32 secuencias), que aproxima la Fisher exacta por token (1.05x, Spearman 0.86) y
es comparable entre matrices sin pesos externos.

1. Medición (mode="tube_options", en cascada con H_w por token y bloque en orden, ADMM-H con búsqueda de alpha):
   por matriz, para b en {b0 - 1, b0, b0 + 1} (b0 del mapa K-FAC del presupuesto) y (r, rho) en OPTIONS, el error
   funcional, los bits (contabilidad unificada), el costo K-FAC y la Fisher exacta en la muestra.
2. Repartos al mismo promedio de bits que la referencia (mapa K-FAC, r = 16, rho = 0.0025), lagrangiano + sobrante
   por mejor cociente:
     fisher_all   todas las opciones, costo K-FAC            (la tríada con reparto correcto)
     fisher_q     solo Q (r = 0, rho = 0), costo K-FAC       (cuantización pura con el mismo reparto)
     herr_all     todas las opciones, costo alpha_l * err_l  (el criterio viejo, para aislar el efecto de la vara)
3. Evaluación en cascada de los repartos y de la referencia, misma corrida: KL de validación, PPL val y test.

Segunda tanda (--arms fisher_exact fisherq_exact, sobre las mismas curvas): el costo K-FAC sobreestima v_proj ~20x
y por eso fisher_all gasta de más ahí (L+S en 7/12 v_proj) mientras herr_all la deja en Q sola con b0-1 (9/12) y
gana en las tres corridas. Predicción: fisher_exact deja v_proj en Q sola o solo S, iguala o mejora a herr_all en
val (dentro de ±0.3 o a favor) en las tres; fisherq_exact sigue perdiendo contra la referencia por más de 0.3.

Tercera tanda (--tag _g, brazos *_g, --k 3): grupo libre. Hasta acá Q sola solo tenía g = 256 y b entero, o sea
tres puntos por matriz separados por 1 bit, mientras la tríada tenía cinco por cada b. Se agregan Q sola con g = 128 y
64 (b + 0.25 y b + 0.5 bits) y, por simetría, solo S y L+S con g = 128. Los brazos sin sufijo siguen restringidos a
g = 256 (misma definición que antes); los *_g eligen entre todas las opciones. Cada brazo se evalúa en --k
realizaciones (k >= 1: perturbación 1e-5 de W, cascade_noise.py), porque una sola corrida tiene sd ~0.3 de PPL val.
Predicción: fisherq_exact_g mejora a fisherq_exact entre 0.2 y 0.6 de PPL val (media) y baja su KL; fisher_exact_g
no se distingue de fisher_exact (menos de 0.3); la tríada repartida le sigue ganando a Q sola repartida con grupo
libre por 0.4 o más de PPL val y 5% o más de KL val en la media de las realizaciones. Si la última falla, la
ventaja de la tríada en el reparto venía de la granularidad de bits y no de L y S.

Cuarta tanda (mismas curvas _g, --k 3): ablaciones del reparto, para saber si L aporta algo. fisher_nol_g reparte
sin L (Q sola y Q + S, grupo libre), fisher_nos_g sin S (Q sola y Q + L, grupo libre) y fisher_bonly deja la tríada
fija (r = 16, rho = 0.0025, g = 256) y mueve solo b. Predicción (de la Fisher prevista con g = 256: sin L +4 a 5%,
sin S +11 a 15%, solo b +8%): fisher_nol_g no se distingue de fisher_exact_g en PPL val (menos de 0.3 en la media)
y su KL val sube entre 0 y 5%; fisher_nos_g pierde 0.3 a 0.7 de PPL val y 5% o más de KL; fisher_bonly queda 0.2 a
0.5 detrás de fisher_exact y le gana a la referencia por 0.4 o más. Si fisher_nol_g empata, L previa no aporta en
el reparto y el método es Q + S repartido, con L dentro del pase como única candidata para L.

Predicción escrita antes de correr: fisher_all elige L (r = 16) en menos de la mitad de las matrices y S casi nunca,
y gasta esos bits en subir b de fc1/fc2; fisher_all mejora a la referencia en val en 0.3 o más; fisher_q queda
entre la referencia y fisher_all (la tríada gana a Q sola por menos de 0.3 a igual reparto); herr_all no mejora a la
referencia.

Se puede frenar y relanzar con los mismos argumentos: la medición y cada brazo guardan un punto de control por bloque
(checkpoints/, pipeline.run_compression_mode(checkpoint=...)) y los brazos que ya están en el JSON se saltean
(--redo los recalcula). El punto de control solo se usa si coinciden los argumentos y el commit.

Uso (desde la raíz del repositorio):  python fisher_alloc.py [--budget 3.0] [--seed 42] [--tag x] [--measure_only]
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import torch

from pipeline import DEV, evaluate_ppl, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import TUBE, get_wikitext2_val
from cascade_fisher import kl_val, N_EVAL
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
CKPT = Path(__file__).resolve().parent / "checkpoints"  # puntos de control por bloque (fuera de git)
ALPHA_PATH = Path(__file__).resolve().parent / "sensitivities" / "opt125m_output_sensitivities.pt"
OPTIONS = [dict(db=db, r=r, sparsity=sp, base=(db == 0 and r == 16 and sp == 0.0025))
           for db in (-1, 0, 1) for r, sp in ((0, 0.0), (0, 0.0025), (16, 0.0), (16, 0.0025), (32, 0.005))]
# Grupo libre (--tag con "_g"): Q sola con g = 128 y 64, solo S y L+S con g = 128
OPTIONS_G = OPTIONS + [dict(db=db, r=r, sparsity=sp, g=g) for db in (-1, 0, 1)
                       for r, sp, g in ((0, 0.0, 128), (0, 0.0, 64), (0, 0.0025, 128), (16, 0.0025, 128))]
ARMS_ALL = ["ref", "fisher_all", "fisher_q", "herr_all", "fisher_exact", "fisherq_exact", "fisher_exact_g",
            "fisherq_exact_g", "fisher_nol_g", "fisher_nos_g", "fisher_bonly"]
CFG = dict(TUBE, quantizer="admm_h", grid="search", true_sequential=True)


def solve(mats: Dict[str, Any], budget: float, cost_key: str, allowed) -> Dict[str, Dict[str, Any]]:
    """min sum_l cost_l(o_l) + lam * sum_l p_l bits_l(o_l) con lam tal que el promedio de bits iguale el presupuesto;
    el sobrante se gasta por mejor cociente de mejora por bit."""
    P = sum(v["p"] for v in mats.values())
    opts = {k: [o for o in v["options"] if allowed(o)] for k, v in mats.items()}

    def cost(k, o):
        return mats[k]["alpha"] * o["err"] if cost_key == "herr" else o[cost_key]

    def at(lam: float):
        return {k: min(opts[k], key=lambda o: cost(k, o) + lam * mats[k]["p"] * o["bits"]) for k in mats}

    def mean_bits(choice) -> float:
        return sum(mats[k]["p"] * choice[k]["bits"] for k in mats) / P

    lo, hi = 1e-20, 1e6
    for _ in range(300):
        mid = math.sqrt(lo * hi)
        if mean_bits(at(mid)) > budget:
            lo = mid
        else:
            hi = mid
    choice = at(hi)
    while True:
        spent, best, best_gain = mean_bits(choice), None, 0.0
        for k in mats:
            cur = choice[k]
            for o in opts[k]:
                step = mats[k]["p"] * (o["bits"] - cur["bits"]) / P
                if step <= 0 or spent + step > budget + 1e-9:
                    continue
                gain = (cost(k, cur) - cost(k, o)) / step
                if gain > best_gain:
                    best, best_gain = (k, o), gain
        if best is None:
            return choice
        choice[best[0]] = best[1]


def describe(mats, choice, bit_map) -> Dict[str, Any]:
    P = sum(v["p"] for v in mats.values())
    counts: Dict[str, int] = {}
    by_type: Dict[str, Dict[str, int]] = {}
    for k, c in choice.items():
        tag = f"b{c['wbits']} r{c['r']} rho{c['sparsity']} g{c.get('g', 256)}"
        counts[tag] = counts.get(tag, 0) + 1
        t = k.split(".")[-1]
        by_type.setdefault(t, {})
        lab = f"{'L' if c['r'] else '-'}{'S' if c['sparsity'] else '-'} db{c['wbits'] - bit_map[k]:+d}"
        if c.get("g", 256) != 256:
            lab += f" g{c['g']}"
        by_type[t][lab] = by_type[t].get(lab, 0) + 1
    return {"bits": sum(mats[k]["p"] * c["bits"] for k, c in choice.items()) / P,
            "pred_kfac": sum(c["kfac"] for c in choice.values()),
            "pred_fisher": sum(c["fisher"] for c in choice.values()),
            "n_L": sum(1 for c in choice.values() if c["r"] > 0),
            "n_S": sum(1 for c in choice.values() if c["sparsity"] > 0),
            "mean_db": sum(mats[k]["p"] * (c["wbits"] - bit_map[k]) for k, c in choice.items()) / P,
            "counts": counts, "by_type": by_type}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--measure_only", action="store_true")
    ap.add_argument("--arms", nargs="+", default=["ref", "fisher_all", "fisher_q", "herr_all"],
                    choices=ARMS_ALL,
                    help="brazos a evaluar; si el JSON de salida existe, se agregan a los que ya tiene")
    ap.add_argument("--gfree", action="store_true", help="medir también las opciones de grupo libre (OPTIONS_G)")
    ap.add_argument("--k", type=int, default=1, help="realizaciones por brazo (k >= 1 perturba W en 1e-5)")
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--redo", action="store_true", help="recalcular los brazos que ya están en el JSON de salida")
    args = ap.parse_args()
    options = OPTIONS_G if args.gfree else OPTIONS
    tag = f"_b{args.budget}_s{args.seed}{args.tag}"
    curves_path = RESULTS / f"fisher_curves{tag}.json"
    out_path = RESULTS / f"fisher_alloc{tag}.json"
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == args.budget)
    alpha = torch.load(ALPHA_PATH, map_location="cpu", weights_only=False)

    set_seed(args.seed)
    dataloader, testenc = get_wikitext2(nsamples=128, seed=args.seed, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=args.seed)
    cfg = dict(CFG, token_weights=tokw)

    # 1. Medición
    if curves_path.exists():
        mats = json.loads(curves_path.read_text())["mats"]
        print("curvas leídas de", curves_path, flush=True)
    else:
        set_seed(args.seed)
        model = get_opt("facebook/opt-125m")
        c_ = {k: v for k, v in cfg.items() if k != "mode"}
        out = run_compression_mode(model, dataloader, DEV, mode="tube_options", nsamples=128, bit_map=bit_map,
                                   options=options, alt_fisher="token", cross_seed=args.seed + 21,
                                   checkpoint=str(CKPT / f"fisher_curves{tag}.pt"), **c_)
        mats = {}
        for s in out["layer_stats"]:
            k = f"{s['layer_idx']}.{s['layer_name']}"
            mats[k] = {"p": s["numel"], "options": s["options"], "alpha": float(alpha[f"model.decoder.layers.{k}"])}
        curves_path.write_text(json.dumps({"budget": args.budget, "seed": args.seed, "options": options, "cfg": CFG,
                                           "bit_map": bit_map, "mats": mats, "git": GIT}, indent=2))
        print("medición lista:", curves_path, flush=True)
        del model
        torch.cuda.empty_cache()

    # 2. Repartos
    P = sum(v["p"] for v in mats.values())
    ref_choice = {k: next(o for o in v["options"] if o["wbits"] == bit_map[k] and o["r"] == 16 and o["sparsity"] == 0.0025
                       and o.get("g", 256) == 256)
                  for k, v in mats.items()}
    base_bits = sum(mats[k]["p"] * ref_choice[k]["bits"] for k in mats) / P
    g256 = lambda o: o.get("g", 256) == 256  # noqa: E731
    q_only = lambda o: o["r"] == 0 and o["sparsity"] == 0.0  # noqa: E731
    allocs = {
        "fisher_all": solve(mats, base_bits, "kfac", g256),
        "fisher_q": solve(mats, base_bits, "kfac", lambda o: q_only(o) and g256(o)),
        "herr_all": solve(mats, base_bits, "herr", g256),
        # Fisher exacta en la muestra como costo: K-FAC sobreestima v_proj ~20x (fisher_alloc b975ec3) y
        # distorsiona el reparto entre matrices; la exacta es comparable entre matrices por construcción
        "fisher_exact": solve(mats, base_bits, "fisher", g256),
        "fisherq_exact": solve(mats, base_bits, "fisher", lambda o: q_only(o) and g256(o)),
        # Grupo libre: todas las opciones medidas (iguales a los de arriba si las curvas no traen g != 256)
        "fisher_exact_g": solve(mats, base_bits, "fisher", lambda o: True),
        "fisherq_exact_g": solve(mats, base_bits, "fisher", q_only),
        # Ablaciones del reparto (cuarta tanda): sin L (Q + S), sin S (Q + L) y tríada fija moviendo solo b
        "fisher_nol_g": solve(mats, base_bits, "fisher", lambda o: o["r"] == 0),
        "fisher_nos_g": solve(mats, base_bits, "fisher", lambda o: o["sparsity"] == 0.0),
        "fisher_bonly": solve(mats, base_bits, "fisher",
                              lambda o: o["r"] == 16 and o["sparsity"] == 0.0025 and g256(o)),
    }
    plans = {"ref": describe(mats, ref_choice, bit_map)}
    for name, ch in allocs.items():
        plans[name] = describe(mats, ch, bit_map)
    for name, pl in plans.items():
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pl.items() if k != "counts"}, flush=True)
    result: Dict[str, Any] = {"budget": args.budget, "seed": args.seed, "base_bits": base_bits, "plans": plans,
                              "option_maps": {n: {k: {"wbits": c["wbits"], "r": c["r"], "sparsity": c["sparsity"],
                                                      "g": c.get("g", 256)}
                                                  for k, c in ch.items()} for n, ch in allocs.items()},
                              "cfg": CFG, "git": GIT}
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        result["arms"] = prev.get("arms", {})
        result["git_prev"] = prev.get("git")
    if args.measure_only:
        out_path.write_text(json.dumps(result, indent=2))
        return

    # 3. Evaluación en cascada, misma corrida
    seqlen = 2048
    batches = [valenc.input_ids[:, i * seqlen:(i + 1) * seqlen].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        ref = get_opt("facebook/opt-125m").to(DEV).eval()
        ref_lp = [torch.log_softmax(ref(b).logits.float(), -1).half().cpu() for b in batches]
        del ref
        torch.cuda.empty_cache()
    arms = result.get("arms", {})
    # Realización afuera, brazos adentro: si se corta, quedan todos los brazos con las mismas realizaciones
    for k, arm in [(k, a) for k in range(args.k) for a in args.arms]:
        name = arm if k == 0 else f"{arm}#k{k}"
        if name in arms and not args.redo:
            print("ya está, se saltea:", name, flush=True)
            continue
        set_seed(args.seed)
        model = get_opt("facebook/opt-125m")
        kw = {"bit_map": bit_map} if arm == "ref" else {"option_map": result["option_maps"][arm]}
        if k > 0:
            kw["perturb"] = (args.eps, k)
        out = run_compression_mode(model, dataloader, DEV, nsamples=128,
                                   checkpoint=str(CKPT / f"fisher_alloc{tag}_{name.replace('#', '_')}.pt"), **kw, **cfg)
        model = model.to(DEV).eval()
        with torch.no_grad():
            arms[name] = {"git": GIT, "bits": out["avg_effective_bits"], "kl_val": kl_val(model, ref_lp, batches),
                          "ppl_val": evaluate_ppl(model, valenc, DEV), "ppl_test": evaluate_ppl(model, testenc, DEV),
                          "func_err": {f"{s['layer_idx']}.{s['layer_name']}": s["functional_error"]
                                       for s in out["layer_stats"]}}
        print(name, {k_: v for k_, v in arms[name].items() if k_ != "func_err"}, flush=True)
        result["arms"] = arms
        out_path.write_text(json.dumps(result, indent=2))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
