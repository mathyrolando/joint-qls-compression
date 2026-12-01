#!/usr/bin/env python3
"""
Diagnóstico de por qué la mejora por matriz de v3 no llega a la KL (2026-11-21). Paso 2: intercambios.

Con los pesos fijos de diag_save.py (actual, v3 en su cascada, hybrid = v3 sobre las entradas del actual), sobre las 16
ventanas de validación de la KL val (las de cascade_v3), todo determinista:
  full      KL del modelo entero de cada brazo (control: actual 0.2473, v3 0.2430 en cascade_v3)
  iso       KL con UNA sola matriz cuantizada sobre el original, para las 72 y cada brazo. Contra la Fisher por matriz
            (fisher_v3_val.json, misma E que hybrid) decide si la Fisher predice el daño de una matriz sola (causa C)
  cum       KL con los bloques 0..l cuantizados, l = 0..11, cada brazo
  single    un solo bloque cuantizado; con cum da la partición de SNR por bloque (arXiv 2608.08188, ec. 10 a 17):
            T_l = F^q(H^q) - F^fp(H^fp) (cum_l), P_l = F^fp(H^q) - F^fp(H^fp) (cum_{l-1} en el bloque l),
            C_l = F^q(H^fp) - F^fp(H^fp) (single_l), I_l = T - P - C; energías y <P, C> por bloque (causa A)
  ctx       KL del actual con UNA matriz cambiada por la de hybrid (72), y con grupos (por tipo, por bits, por mitad de
            la red): cuánto rinde la mejora de v3 dentro del modelo ya cuantizado, contra lo que rinde sola (causa B)

Uso (desde la raíz del repositorio):  python diag_swap.py
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import torch

from pipeline import DEV, find_sublayers, get_opt
from test_shift import get_wikitext2_val
from provenance import GIT

LAB = Path(__file__).resolve().parent
OUT = LAB / "results" / "diag_swap_b3.0_s42.json"
N_EVAL, SEQ = 16, 2048
ARMS = ("actual", "v3", "hybrid")


def main():
    t0 = time.time()
    saved = torch.load(LAB / "checkpoints" / "diag_weights.pt", weights_only=False)
    wbits = saved["wbits"]
    model = get_opt("facebook/opt-125m").to(DEV).eval()
    layers = model.model.decoder.layers
    nblk = len(layers)
    lins = {}
    for i, layer in enumerate(layers):
        for name, lin in find_sublayers(layer).items():
            lins[(i, name)] = lin
    keys = list(lins)
    src = {"orig": {k: lins[k].weight.data.clone() for k in keys}}
    for a in ARMS:
        src[a] = {k: saved[a][k].to(DEV) for k in keys}
    cur = {k: "orig" for k in keys}

    def setcfg(cfg):
        """cfg: dict key -> etiqueta de fuente; lo que no está queda en orig."""
        for k in keys:
            lab = cfg.get(k, "orig")
            if cur[k] != lab:
                lins[k].weight.data.copy_(src[lab][k])
                cur[k] = lab

    hid = {}
    hooks = [layers[i].register_forward_hook(
        (lambda i: lambda m, inp, out: hid.__setitem__(i, (out[0] if isinstance(out, tuple) else out).float()))(i))
        for i in range(nblk)]

    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    ntok = sum(b.numel() for b in batches)

    # Configuraciones
    cfgs = {}
    for a in ARMS:
        cfgs[f"full|{a}"] = {k: a for k in keys}
        for l in range(nblk):
            cfgs[f"cum|{a}|{l}"] = {k: a for k in keys if k[0] <= l}
            cfgs[f"single|{a}|{l}"] = {k: a for k in keys if k[0] == l}
        for k in keys:
            cfgs[f"iso|{a}|{k[0]}|{k[1]}"] = {k: a}
    base = {k: "actual" for k in keys}
    for k in keys:
        cfgs[f"ctx|{k[0]}|{k[1]}"] = {**base, k: "hybrid"}
    types = sorted({k[1] for k in keys})
    groups = {**{f"type:{t}": [k for k in keys if k[1] == t] for t in types},
              **{f"bits:{b}": [k for k in keys if wbits[k] == b] for b in sorted(set(wbits.values()))},
              "blocks:0-5": [k for k in keys if k[0] < 6], "blocks:6-11": [k for k in keys if k[0] >= 6]}
    for l in range(nblk):
        groups[f"prefix:{l}"] = [k for k in keys if k[0] <= l]
    for g, ks in groups.items():
        cfgs[f"group|{g}"] = {**base, **{k: "hybrid" for k in ks}}
    need_hid = {n for n in cfgs if n.startswith(("cum|", "single|"))}

    kl = {n: 0.0 for n in cfgs}
    snr = {a: [{q: 0.0 for q in ("S2", "T2", "P2", "C2", "I2", "PC", "PI", "CI", "Rin")} for _ in range(nblk)]
           for a in ARMS}
    with torch.no_grad():
        for bi, b in enumerate(batches):
            setcfg({})
            lr = torch.log_softmax(model(b).logits.float(), -1)
            Hfp = {i: hid[i].clone() for i in range(nblk)}
            store = {}
            for n, cfg in cfgs.items():
                setcfg(cfg)
                lp = torch.log_softmax(model(b).logits.float(), -1)
                kl[n] += float((lr.exp() * (lr - lp)).sum())
                del lp
                if n in need_hid:
                    store[n] = {i: (hid[i] - Hfp[i]) for i in range(nblk)}
                if n.startswith("single|"):
                    # Del single solo hace falta el bloque propio
                    l = int(n.split("|")[2])
                    store[n] = {l: store[n][l]}
                elif n.startswith("cum|"):
                    l = int(n.split("|")[2])
                    store[n] = {i: store[n][i] for i in (l, l + 1) if i < nblk}
            for a in ARMS:
                for l in range(nblk):
                    T = store[f"cum|{a}|{l}"][l]
                    P = store[f"cum|{a}|{l - 1}"][l] if l > 0 else torch.zeros_like(T)
                    C = store[f"single|{a}|{l}"][l]
                    I = T - P - C
                    d = snr[a][l]
                    d["S2"] += float((Hfp[l] ** 2).sum())
                    d["T2"] += float((T ** 2).sum())
                    d["P2"] += float((P ** 2).sum())
                    d["C2"] += float((C ** 2).sum())
                    d["I2"] += float((I ** 2).sum())
                    d["PC"] += float((P * C).sum())
                    d["PI"] += float((P * I).sum())
                    d["CI"] += float((C * I).sum())
                    d["Rin"] += float((store[f"cum|{a}|{l - 1}"][l - 1] ** 2).sum()) if l > 0 else 0.0
            del store, Hfp
            torch.cuda.empty_cache()
            print(f"lote {bi + 1}/{N_EVAL}  {time.time() - t0:.0f} s", flush=True)
    for h in hooks:
        h.remove()
    kl = {n: v / ntok for n, v in kl.items()}

    # Fisher por matriz (muestra de validación, E de hybrid sobre las entradas del actual)
    fv = json.loads((LAB / "results" / "fisher_v3_val_b3.0_s42.json").read_text())["per_matrix"]
    fisher = {f"{r['layer_idx']}|{r['layer_name']}": {"actual": r["fisher_actual"], "hybrid": r["fisher_v3"],
                                                      "f_actual": r["f_actual"], "f_v3": r["f_v3"]} for r in fv}
    meta = {f"{k[0]}|{k[1]}": {**saved["hybrid_meta"][k], "wbits": wbits[k]} for k in keys}

    result = {"git": GIT, "git_weights": {a: saved.get("git_" + a) for a in ("actual", "v3")},
              "bits": {a: saved.get(a + "_bits") for a in ("actual", "v3")}, "n_tokens": ntok, "kl": kl,
              "snr": snr, "fisher_val": fisher, "meta": meta, "seconds": time.time() - t0}
    OUT.write_text(json.dumps(result, indent=1))
    print("escrito", OUT, f"{time.time() - t0:.0f} s")
    print("full", {a: kl[f"full|{a}"] for a in ARMS})


if __name__ == "__main__":
    main()
