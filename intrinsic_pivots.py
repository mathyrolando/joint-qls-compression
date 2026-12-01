#!/usr/bin/env python3
"""
¿Cuánto bajaría el error de Q si L entrara dentro del pase de cuantización (GPTQ-intrinsic LoRA, arXiv 2606.01412)?
Medición sin cuantizar nada, solo con la hessiana de cada matriz, en CPU.

Derivación.  GPTQ recorre las columnas de entrada t = 1..N; el error de redondeo e_t de la coordenada t se compensa
con las coordenadas posteriores y deja un costo e_t^2 / U_tt^2, con H^-1 = U^T U (U triangular superior).  1/U_tt^2
es el complemento de Schur de H_tt respecto de las coordenadas posteriores.  Con ruido de redondeo de varianza
delta^2/12 el error esperado por fila es (delta^2/12) * P, P = sum_t 1/U_tt^2 ("suma de pivotes").
GPTQ-intrinsic agrega r coordenadas continuas X V_r (V_r = r autovectores principales de H) que nunca se cuantizan:
todas las coordenadas las tienen como posteriores.  El complemento de Schur de H respecto de esas r coordenadas es
H - V_r S_r V_r^T, así que el método equivale a GPTQ sobre la hessiana sin sus r direcciones principales.  El cociente
P_r / P_0 es entonces la baja de error prevista a igual paso delta, con factores en precisión completa.

Vara de comparación a igual bits: gastar db bits más en Q baja el error por 4^-db.  L de rango r con b_f bits por
entrada cuesta db = r (m + n) b_f / (m n).  L dentro del pase paga si P_r / P_0 < 4^-db.

Predicción escrita antes de correr: las 16 direcciones principales concentran cerca de la mitad de tr(H), pero la
suma de pivotes pesa más las coordenadas tardías; mediana de P_16 / P_0 entre 0.60 y 0.85 en las matrices de entrada
768 (por debajo de 0.84, el umbral con factores de 3 bits en 768x768), y más cerca de 1 en fc2 (entrada 3072).
Las dos formas de calcularlo (hessiana aumentada y hessiana deflactada) coinciden dentro del 2%.

Uso (desde la raíz del repositorio, sin GPU):  CUDA_VISIBLE_DEVICES= python intrinsic_pivots.py [--nseq 32] [--ranks 8 16 32]
"""
from __future__ import annotations
import argparse
import json
import os
import statistics as st
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
import torch  # noqa: E402
from transformers import OPTForCausalLM  # noqa: E402

from data_loader import get_wikitext2, set_seed  # noqa: E402
from provenance import GIT  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def pivot_sum(H: torch.Tensor, n_first: int) -> float:
    """sum_{t < n_first} 1/U_tt^2 con H^-1 = U^T U: costo de GPTQ por unidad de varianza de redondeo."""
    Hinv = torch.linalg.inv(H)
    Hinv = (Hinv + Hinv.T) / 2
    U = torch.linalg.cholesky(Hinv, upper=True)
    return float((1.0 / U.diagonal()[:n_first] ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nseq", type=int, default=32)
    ap.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    assert not torch.cuda.is_available()
    torch.set_num_threads(6)
    set_seed(args.seed)
    dataloader, _ = get_wikitext2(nsamples=128, seed=args.seed, model="facebook/opt-125m")
    model = OPTForCausalLM.from_pretrained("facebook/opt-125m", torch_dtype=torch.float32).eval()
    lins = {(bi, n): m for bi, blk in enumerate(model.model.decoder.layers)
            for n, m in blk.named_modules() if isinstance(m, torch.nn.Linear)}
    Hs = {k: torch.zeros(m.in_features, m.in_features, dtype=torch.float64) for k, m in lins.items()}
    cnt = {k: 0 for k in lins}

    def hook(k):
        def f(_, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
            Hs[k] += x.T @ x
            cnt[k] += x.shape[0]
        return f

    hs = [m.register_forward_hook(hook(k)) for k, m in lins.items()]
    with torch.no_grad():
        for j, batch in enumerate(dataloader[:args.nseq]):
            model(batch[0])
            print("secuencia", j + 1, flush=True)
    for h in hs:
        h.remove()

    rows = []
    for (bi, n), H in Hs.items():
        H = H / cnt[(bi, n)]
        N = H.shape[0]
        m_out = lins[(bi, n)].out_features
        lam = args.damp * float(H.diagonal().mean())
        evals, evecs = torch.linalg.eigh(H)
        evals, evecs = evals.flip(0), evecs.flip(1)
        I = torch.eye(N, dtype=torch.float64)
        P0 = pivot_sum(H + lam * I, N)
        row = {"block": bi, "name": n, "n_in": N, "n_out": m_out, "trH": float(H.trace()), "P0": P0,
               "P0_over_trH": P0 / float(H.trace() + lam * N), "ranks": {}}
        for r in args.ranks:
            V = evecs[:, :r]
            Hdef = H - (V * evals[:r]) @ V.T
            P_def = pivot_sum(Hdef + lam * I, N)
            HV = H @ V
            Haug = torch.cat([torch.cat([H, HV], 1), torch.cat([HV.T, V.T @ HV], 1)], 0)
            P_aug = pivot_sum(Haug + lam * torch.eye(N + r, dtype=torch.float64), N)
            db3 = r * (N + m_out) * 3 / (N * m_out)
            row["ranks"][r] = {"top_frac": float(evals[:r].sum() / evals.sum()), "ratio_def": P_def / P0,
                               "ratio_aug": P_aug / P0, "bits_L_3b": db3, "threshold_3b": 4 ** -db3,
                               "threshold_6b": 4 ** -(2 * db3)}
        rows.append(row)
        print(bi, n, {r: (round(v["top_frac"], 3), round(v["ratio_def"], 3), round(v["ratio_aug"], 3),
                          round(v["threshold_3b"], 3)) for r, v in row["ranks"].items()}, flush=True)

    summary = {}
    for kind in sorted({r["name"].split(".")[-1] for r in rows}):
        sub = [r for r in rows if r["name"].split(".")[-1] == kind]
        summary[kind] = {r: {"median_ratio_def": st.median(x["ranks"][r]["ratio_def"] for x in sub),
                             "median_top_frac": st.median(x["ranks"][r]["top_frac"] for x in sub),
                             "threshold_3b": sub[0]["ranks"][r]["threshold_3b"],
                             "n_pays_3b": sum(x["ranks"][r]["ratio_def"] < x["ranks"][r]["threshold_3b"] for x in sub),
                             "n": len(sub)} for r in args.ranks}
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)
    (RESULTS / f"intrinsic_pivots{args.tag}.json").write_text(json.dumps(
        {"git": GIT, "nseq": args.nseq, "seed": args.seed, "damp": args.damp, "rows": rows, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
