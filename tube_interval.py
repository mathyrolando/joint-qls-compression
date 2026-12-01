#!/usr/bin/env python3
"""
¿Conviene que Q use el intervalo que optimizó el tubo? (OPT-125M.)

Para cada una de las 72 matrices se corre el tubo una vez y el MISMO target W - L - S se cuantiza con
ADMM-H de tres maneras, que solo difieren en el intervalo inicial de Q (tube.tube_compress, `grid`):
  search      búsqueda de alpha de ADMM-H (lo que se usa hoy)
  tube        el lo, hi que el tubo optimizó junto con L
  tube_refit  lo, hi reoptimizados con el modelo del tubo sobre el target final (L ya cuantizada)
El reajuste de escalas de ADMM-Q queda activo en las tres. Se guarda también el error que predice el
modelo del tubo para "tube" y "tube_refit", y el de Q sola (ADMM-H, mismo g) como referencia.

H del modelo sin comprimir (una pasada de calibración, 128 muestras, semilla 42), b = 3 fijo en todas las
matrices, configuración del tubo de test_shift.TUBE.

Corre en GPU si hay; con HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= corre en CPU.

Uso (desde la raíz del repositorio):
    python tube_interval.py
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from pipeline import get_opt, find_sublayers
from engine import BipartiteQuantEngine
from data_loader import get_wikitext2, set_seed
from tube import tube_compress
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
NSAMPLES, SEED = 128, 42
GRIDS = ("tube", "tube_refit", "tube_refit_z")
TUBE = dict(rank=16, sparsity=0.0025, groupsize=256, l_bits=3, s_val_bits=4, s_index="rowcount",
            alpha_min=0.70, quantizer="admm_h")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wbits", type=int, default=3)
    ap.add_argument("--blocks", type=int, default=12, help="cantidad de bloques desde el 0")
    ap.add_argument("--tag", default="", help="sufijo del archivo de resultados")
    args = ap.parse_args()
    WBITS = args.wbits
    OUT = RESULTS / ("tube_interval.json" if (WBITS, args.blocks) == (3, 12)
                     else f"tube_interval_b{WBITS}_blk{args.blocks}{args.tag}.json")
    torch.set_num_threads(4)
    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=NSAMPLES, seed=SEED, model="facebook/opt-125m")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_opt("facebook/opt-125m").to(dev)
    model.config.use_cache = False
    layers = model.model.decoder.layers
    inps = torch.zeros((NSAMPLES, model.seqlen, model.config.hidden_size), dtype=next(model.parameters()).dtype, device=dev)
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

    rows = []
    for li, blk in enumerate(layers):
        if li >= args.blocks:
            break
        subset = find_sublayers(blk)
        engines = {name: BipartiteQuantEngine(subset[name]) for name in subset}
        handles = [subset[n].register_forward_hook(
            (lambda name: lambda _, i, o: engines[name].add_batch(i[0].data, o.data))(n)) for n in subset]
        for j in range(NSAMPLES):
            blk(inps[j].unsqueeze(0), attention_mask=mask)
        for h in handles:
            h.remove()
        for name, eng in engines.items():
            q = eng.run_admmq(wbits=WBITS, groupsize=TUBE["groupsize"], alpha_min=0.70, scale="hessian")
            r = tube_compress(eng, wbits=WBITS, grid="search", compare_grids=GRIDS, **TUBE)
            rec = {"layer": li, "matrix": name, "q_only": q["functional_error"], "q_only_bits": q["effective_bits"],
                   "tube_bits": r["bits"], **{f"err_{k}": v for k, v in r["grid_errors"].items()},
                   **{f"pred_{k}": v for k, v in r["model_pred"].items()},
                   **{f"clip_{k}": v for k, v in r["grid_clip"].items()}}
            rows.append(rec)
            print(li, name, {k: round(v, 4) for k, v in rec.items() if isinstance(v, float)}, flush=True)
        for j in range(NSAMPLES):
            inps[j] = blk(inps[j].unsqueeze(0), attention_mask=mask)[0]
        del engines

    def frac_better(a, b):
        return sum(r[a] < r[b] for r in rows) / len(rows)

    def med_ratio(a, b):
        v = torch.tensor([r[a] / r[b] for r in rows])
        return float(v.median())

    summary = {
        "n": len(rows),
        "frac_tube_lt_search": frac_better("err_tube", "err_search"),
        "frac_refit_lt_search": frac_better("err_tube_refit", "err_search"),
        "median_ratio_tube_over_search": med_ratio("err_tube", "err_search"),
        "median_ratio_refit_over_search": med_ratio("err_tube_refit", "err_search"),
        "frac_refit_z_lt_search": frac_better("err_tube_refit_z", "err_search"),
        "median_ratio_refit_z_over_search": med_ratio("err_tube_refit_z", "err_search"),
        "median_ratio_search_over_qonly": med_ratio("err_search", "q_only"),
        "median_ratio_pred_over_real_refit": med_ratio("pred_tube_refit", "err_tube_refit"),
    }
    lp = torch.tensor([[r["pred_tube_refit"], r["err_tube_refit"]] for r in rows]).log()
    summary["corr_log_pred_real_refit"] = float(torch.corrcoef(lp.t())[0, 1])
    OUT.write_text(json.dumps({"model": "facebook/opt-125m", "device": str(dev), "nsamples": NSAMPLES, "seed": SEED, "wbits": WBITS,
                               "tube": TUBE, "H": "modelo sin comprimir", "summary": summary, "per_matrix": rows,
                               "git": GIT}, indent=2))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
