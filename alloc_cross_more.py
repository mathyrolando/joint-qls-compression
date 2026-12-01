#!/usr/bin/env python3
"""
Reparto con cruces y G de 24 secuencias (2026-11-23).

alloc_cross_val mostró que la G de 8 secuencias de alloc_cross está sobreajustada: la búsqueda con cruces explota su
ruido. Acá: G de las 1002 versiones sobre 16 secuencias de calibración nuevas (8 a 23), guardada en
checkpoints/alloc_cross_G16.pt; G24 = (8 G8 + 16 G16) / 24. Con G16 y con G24, repartos propio (mochila con el
término propio), propio_ls (búsqueda local solo con el propio) y cruces (búsqueda local con el daño total), al mismo
presupuesto que la referencia. Daño previsto de cada brazo bajo G8, G16 y G24 (para los de G16, G8 es muestra no
vista). KL val en las 16 ventanas con pesos fijos.

Uso (desde la raíz del repositorio):  python alloc_cross_more.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch

from pipeline import DEV, find_sublayers, get_opt
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from fisher_alloc import solve
from provenance import GIT
from alloc_cross import VERS, SEED, SEQ, local_search
from alloc_cross_val import gmat

LAB = Path(__file__).resolve().parent
G8F = LAB / "checkpoints" / "alloc_cross_G.pt"
G16F = LAB / "checkpoints" / "alloc_cross_G16.pt"
OUT = LAB / "results" / "alloc_cross_more_b3.0_s42.json"


def main():
    t0 = time.time()
    saved = torch.load(VERS, weights_only=False)
    vers, p = saved["versions"], saved["p"]
    P = sum(p.values())
    keys = list(vers)
    flat, mat_of, tags = [], [], []
    for mi, k in enumerate(keys):
        for tg, v in vers[k]["opts"].items():
            flat.append((k, tg, v))
            mat_of.append(mi)
            tags.append(tg)
    g8 = torch.load(G8F, weights_only=False)
    assert g8["flat"] == [(k, tg) for k, tg, _ in flat]
    G8 = g8["G"]
    N = len(flat)
    print("versiones:", N, flush=True)

    model = get_opt("facebook/opt-125m").float().to(DEV).eval()
    model.config.use_cache = False
    layers = model.model.decoder.layers
    lin_of = {f"{i}.{n}": (i, n, l) for i, layer in enumerate(layers) for n, l in find_sublayers(layer).items()}
    if G16F.exists():
        G16 = torch.load(G16F, weights_only=False)["G"]
    else:
        set_seed(SEED)
        dataloader, _ = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
        seqs = [b[0].to(DEV) for b in dataloader[8:24]]
        G16 = gmat(model, layers, lin_of, [(k, v["W"]) for k, _, v in flat], seqs,
                   torch.Generator(device=DEV).manual_seed(SEED + 13))
        torch.save({"G": G16, "flat": g8["flat"], "git": GIT, "seqs": "dataloader[8:24]"}, G16F)
    print("G16 lista", f"{time.time() - t0:.0f} s", flush=True)
    Gs = {"G8": G8, "G16": G16, "G24": (8 * G8 + 16 * G16) / 24}

    cost_bits = torch.tensor([p[k] * v["bits"] / P for k, _, v in flat], dtype=torch.float64)
    idx_of = {(k, tg): i for i, (k, tg, _) in enumerate(flat)}
    ref = [idx_of[(k, vers[k]["base"])] for k in keys]
    budget = float(sum(cost_bits[i] for i in ref))

    def bits_of(c):
        return float(sum(cost_bits[i] for i in c))

    def gn(G, c):
        i = torch.tensor(c)
        return 0.5 * float(G[i][:, i].sum())

    def gn_own(G, c):
        return 0.5 * float(sum(G[i, i] for i in c))

    choices = {"ref": ref}
    iters = {}
    for gname in ("G16", "G24"):
        G = Gs[gname]
        mats = {k: {"p": p[k], "options": [{"wbits": tg[0], "r": tg[1], "sparsity": tg[2], "g": tg[3],
                                            "bits": vers[k]["opts"][tg]["bits"],
                                            "own": 0.5 * float(G[idx_of[(k, tg)], idx_of[(k, tg)]]), "tag": tg}
                                           for tg in vers[k]["opts"]]} for k in keys}
        ch = solve(mats, budget, "own", lambda o: True)
        propio = [idx_of[(k, ch[k]["tag"])] for k in keys]
        ls_own, it_own = local_search(G, mat_of, propio, cost_bits, budget - bits_of(propio), full=False)
        ls_full, it_full = local_search(G, mat_of, propio, cost_bits, budget - bits_of(propio), full=True)
        choices[f"propio_{gname}"] = propio
        choices[f"propio_ls_{gname}"] = ls_own
        choices[f"cruces_{gname}"] = ls_full
        iters[gname] = {"propio_ls": it_own, "cruces": it_full}
    summary = {}
    for n, c in choices.items():
        summary[n] = {"bits": bits_of(c), "n_L": sum(1 for i in c if tags[i][1] > 0),
                      "n_S": sum(1 for i in c if tags[i][2] > 0)}
        for gname, G in Gs.items():
            summary[n][f"gn_{gname}"] = gn(G, c)
            summary[n][f"cross_{gname}"] = gn(G, c) - gn_own(G, c)
        print(n, summary[n], flush=True)

    del model
    torch.cuda.empty_cache()
    model = get_opt("facebook/opt-125m").to(DEV).eval()
    lins = {f"{i}.{n}": l for i, layer in enumerate(model.model.decoder.layers) for n, l in find_sublayers(layer).items()}
    W0 = {k: lins[k].weight.data.clone() for k in keys}
    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(16)]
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
    for gname in ("G16", "G24"):
        a, b_ = summary[f"cruces_{gname}"], summary[f"propio_ls_{gname}"]
        summary[f"cruces_vs_propio_ls_{gname}"] = {"kl_val": a["kl_val"] / b_["kl_val"] - 1,
                                                  **{f"gn_{g}": a[f"gn_{g}"] / b_[f"gn_{g}"] - 1 for g in Gs}}
    OUT.write_text(json.dumps({
        "git": GIT, "git_versions": saved["git"], "n_versions": N, "budget_bits": budget, "summary": summary,
        "search_iters": iters,
        "choices": {n: {keys[mat_of[i]]: list(tags[i]) for i in c} for n, c in choices.items()},
        "seconds": time.time() - t0}, indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
