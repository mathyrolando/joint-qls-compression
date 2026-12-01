#!/usr/bin/env python3
"""
Alternancia con el cuantizador adentro (alternate.py) en matrices reales de OPT-125M, por matriz y sin cascada
(H del modelo sin comprimir, calibración de 128 secuencias, semilla 42).

Por matriz de los bloques elegidos compara el error funcional tr(E H E^T) de:
  base   tubo + ADMM-H con búsqueda de alpha (lo que corre hoy),
  alt    base + alternancia (escala y cero, S, K) con L fija, `--rounds` rondas,
  alt_L  idem con el paso de L (L reajustada al residuo W - Q - S) encendido.
Da el cociente alt/base, qué paso dio el mejor estado y el tiempo de cada variante.

Predicción escrita antes de correr: alt/base < 1 en todas las matrices (por construcción); mediana entre 0.85 y 0.95
(el paso de escala y cero dio -10% en el sintético). alt_L no mejora a alt: L ajustada al residuo absorbe ruido de Q.

Uso (desde la raíz del repositorio):  python alt_check.py [--blocks 1 4 8] [--rounds 3] [--tokw] [--tag x]
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from pipeline import get_opt, find_sublayers
from engine import BipartiteQuantEngine
from data_loader import get_wikitext2, set_seed
from test_shift import TUBE
from tube import tube_compress
from provenance import GIT

RESULTS = Path(__file__).resolve().parent / "results"
NSAMPLES, SEED = 128, 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", type=int, default=[1, 4, 8])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tokw", action="store_true", help="H_w pesada por token (token_weights.py), como en la cascada")
    args = ap.parse_args()
    out_path = RESULTS / f"alt_check{args.tag}.json"
    cfg = {k: v for k, v in TUBE.items() if k != "mode"}
    cfg = dict(cfg, rank=cfg.pop("r"), quantizer="admm_h", grid="search")

    set_seed(SEED)
    dataloader, _ = get_wikitext2(nsamples=NSAMPLES, seed=SEED, model="facebook/opt-125m")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokw = None
    if args.tokw:
        from token_weights import compute_token_weights
        with torch.enable_grad():
            tokw = compute_token_weights(dataloader, NSAMPLES, dev, seed=SEED)
    model = get_opt("facebook/opt-125m").to(dev)
    model.config.use_cache = False
    layers = model.model.decoder.layers
    inps = torch.zeros((NSAMPLES, model.seqlen, model.config.hidden_size), dtype=next(model.parameters()).dtype,
                       device=dev)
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
    with torch.no_grad():
        for li, blk in enumerate(layers):
            if li > max(args.blocks):
                break
            if li in args.blocks:
                subset = find_sublayers(blk)
                engines = {name: BipartiteQuantEngine(subset[name]) for name in subset}
                cur = {"j": 0}

                def add_batch(name):
                    def f(_, i, o):
                        x = i[0].data
                        if tokw is not None:
                            x = x * tokw[(li, name)][cur["j"]].to(x.device, x.dtype).sqrt().reshape(1, -1, 1)
                        engines[name].add_batch(x, o.data)
                    return f
                handles = [subset[n].register_forward_hook(add_batch(n)) for n in subset]
                for j in range(NSAMPLES):
                    cur["j"] = j
                    blk(inps[j].unsqueeze(0), attention_mask=mask)
                for h in handles:
                    h.remove()
                for name, eng in engines.items():
                    rec = {"layer": li, "matrix": name}
                    for tag, extra in (("base", {}), ("alt", {"alt_rounds": args.rounds}),
                                       ("alt_L", {"alt_rounds": args.rounds, "alt_lowrank": True})):
                        torch.manual_seed(SEED)
                        t0 = time.time()
                        r = tube_compress(eng, **cfg, **extra)
                        rec[f"err_{tag}"] = r["functional_error"]
                        rec[f"bits_{tag}"] = r["bits"]
                        rec[f"time_{tag}"] = time.time() - t0
                        if extra:
                            d = r["diagnostics"]
                            rec[f"init_{tag}"] = d["alt_init_err"]
                            rec[f"best_step_{tag}"] = d["alt_best_step"]
                            rec[f"bad_rows_{tag}"] = d["alt_bad_rows"]
                            rec[f"history_{tag}"] = d["alt_history"]
                    rec["ratio_alt"] = rec["err_alt"] / rec["err_base"]
                    rec["ratio_alt_L"] = rec["err_alt_L"] / rec["err_base"]
                    rows.append(rec)
                    print(li, name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                                     if not k.startswith("history")}, flush=True)
                del engines
            for j in range(NSAMPLES):
                inps[j] = blk(inps[j].unsqueeze(0), attention_mask=mask)[0]

    def med(key):
        return float(torch.tensor([r[key] for r in rows]).median())

    summary = {"n": len(rows), "median_ratio_alt": med("ratio_alt"), "median_ratio_alt_L": med("ratio_alt_L"),
               "frac_alt_lt_base": sum(r["ratio_alt"] < 1 for r in rows) / len(rows),
               "frac_alt_L_lt_alt": sum(r["err_alt_L"] < r["err_alt"] for r in rows) / len(rows),
               "median_time_base": med("time_base"), "median_time_alt": med("time_alt"),
               "median_time_alt_L": med("time_alt_L")}
    out_path.write_text(json.dumps({"model": "facebook/opt-125m", "nsamples": NSAMPLES, "seed": SEED, "blocks": args.blocks, "tokw": args.tokw,
                                    "rounds": args.rounds, "tube": TUBE, "summary": summary, "per_matrix": rows,
                                    "git": GIT}, indent=2))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
