#!/usr/bin/env python3
"""
Reparto con cruces en cascada (2026-11-23).

alloc_cross_more eligió dos repartos con las versiones cuantizadas sobre las entradas de la referencia: propio
(mochila con el término propio de G24) y cruces (búsqueda local con el daño total ½ Σ G, G de 24 secuencias), y con
pesos fijos midió −4.4% de KL val. Acá cada reparto se corre en cascada con el método real (cada matriz con su opción
y las entradas de su propio modelo), 3 realizaciones, con la referencia (tubo uniforme) en la misma corrida. Mismo
protocolo que fisher_alloc.py (CFG, H_w, ADMM-H, semilla 42, perturbación 1e-5 para k >= 1).

Uso (desde la raíz del repositorio):  python cascade_cross.py [--k 3]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch

from pipeline import DEV, evaluate_ppl, get_opt, run_compression_mode
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from cascade_fisher import kl_val, N_EVAL
from fisher_alloc import CFG, RESULTS, CKPT
from provenance import GIT

SEED, BUDGET = 42, 3.0
SRC = RESULTS / "alloc_cross_more_b3.0_s42.json"
OUT = RESULTS / "cascade_cross_b3.0_s42.json"
ARMS = {"propio": "propio_G24", "cruces": "cruces_G24"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--eps", type=float, default=1e-5)
    args = ap.parse_args()
    src = json.loads(SRC.read_text())
    option_maps = {a: {k: {"wbits": int(t[0]), "r": int(t[1]), "sparsity": float(t[2]), "g": int(t[3])}
                       for k, t in src["choices"][s].items()} for a, s in ARMS.items()}
    bit_map = json.loads((RESULTS / "fisher_curves_b3.0_s42_g.json").read_text())["bit_map"]

    set_seed(SEED)
    dataloader, testenc = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    from token_weights import compute_token_weights
    with torch.enable_grad():
        tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
    cfg = dict(CFG, token_weights=tokw)

    batches = [valenc.input_ids[:, i * 2048:(i + 1) * 2048].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        ref = get_opt("facebook/opt-125m").to(DEV).eval()
        ref_lp = [torch.log_softmax(ref(b).logits.float(), -1).half().cpu() for b in batches]
        del ref
        torch.cuda.empty_cache()
    result = json.loads(OUT.read_text()) if OUT.exists() else {"git": GIT, "source": str(SRC.name),
                                                                "option_maps": option_maps, "arms": {}}
    arms = result["arms"]
    for k, arm in [(k, a) for k in range(args.k) for a in ("ref", "propio", "cruces")]:
        name = arm if k == 0 else f"{arm}#k{k}"
        if name in arms:
            print("ya está, se saltea:", name, flush=True)
            continue
        set_seed(SEED)
        model = get_opt("facebook/opt-125m")
        kw = {"bit_map": bit_map} if arm == "ref" else {"option_map": option_maps[arm]}
        if k > 0:
            kw["perturb"] = (args.eps, k)
        out = run_compression_mode(model, dataloader, DEV, nsamples=128,
                                   checkpoint=str(CKPT / f"cascade_cross_{name.replace('#', '_')}.pt"), **kw, **cfg)
        model = model.to(DEV).eval()
        with torch.no_grad():
            arms[name] = {"git": GIT, "bits": out["avg_effective_bits"], "kl_val": kl_val(model, ref_lp, batches),
                          "ppl_val": evaluate_ppl(model, valenc, DEV), "ppl_test": evaluate_ppl(model, testenc, DEV)}
        print(name, arms[name], flush=True)
        OUT.write_text(json.dumps(result, indent=2))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
