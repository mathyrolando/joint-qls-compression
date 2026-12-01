#!/usr/bin/env python3
"""
Rivales publicados en el protocolo propio (2026-11-28). Mismo protocolo que cascade_q192.py.

OPT-125M, semilla 42, mapa K-FAC a 3.0 de rd_alloc.json (b medio 2.5), KL val en 16 ventanas de 2048 tokens,
PPL val y test, realización afuera (k = 0 sin perturbar, k >= 1 perturba W en 1e-5 relativo).
Brazos:
  tube       tubo r = 0 + ADMM-H con H_w (referencia; con k = 0 debe dar KL val 0.2473 como cascade_v3)
  gptq_g192  GPTQ del motor (vendorizado, con búsqueda de escala), H = XX^T, g = 192: 2.667 bits, igual a v3
  gptq_g128  lo mismo con g = 128: 2.75 bits (configuración publicada habitual, gasta más que v3)
  srr_r4     SRR (srr.py) con ADMM-H, r = 4, L en 16 bits, g = 256: 2.75 bits (su punto más barato con este mapa)
  awq_g192   AWQ oficial (external/llm-awq): búsqueda de escala y recorte con w_bit = 3, después cada matriz se
  awq_g128   cuantiza con su b del mapa (AWQ no admite b por matriz: adaptación propia). 2.667 y 2.75 bits
Los rivales usan su vara publicada (H, sin pesos por token) y calibración en orden como el tubo; AWQ usa su
propia calibración (128 tramos de 512 tokens de la misma muestra).

Uso (desde la raíz del repositorio):  python rivals_cascade.py [--k 3] [--arms ...]
"""
from __future__ import annotations
import argparse
import json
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
    "tube": dict(BASE, r=0),
    "gptq_g192": dict(mode="q_bitmap", groupsize=192, quantizer="gptq", true_sequential=True),
    "gptq_g128": dict(mode="q_bitmap", groupsize=128, quantizer="gptq", true_sequential=True),
    "srr_r4": dict(mode="srr", r=4, groupsize=256, l_bits=16, alpha_min=0.70, quantizer="admm_h",
                   true_sequential=True),
    "awq_g192": {"awq": True, "groupsize": 192},
    "awq_g128": {"awq": True, "groupsize": 128},
}
USES_TOKW = {"tube"}


def perturb_model(model, eps, k):
    """Misma idea que perturb de pipeline: W += eps * std(W) * ruido, semilla por realización y matriz."""
    for i, layer in enumerate(model.model.decoder.layers):
        lins = {n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        for j, n in enumerate(sorted(lins)):
            W = lins[n].weight.data
            g = torch.Generator(device=W.device).manual_seed(k * 100003 + i * 16 + j)
            W.add_(eps * W.float().std().to(W.dtype) * torch.randn(W.shape, generator=g, device=W.device, dtype=W.dtype))


def run_awq_map(model, bit_map, groupsize, dataloader):
    from awq_runner import REPO_AWQ  # agrega external/llm-awq al path
    from awq.quantize.pre_quant import run_awq, get_blocks, get_named_linears
    from awq.quantize.quantizer import pseudo_quantize_tensor
    assert REPO_AWQ.exists()
    q_config = {"zero_point": True, "q_group_size": groupsize}
    seqlen = 512
    calib = []
    for inp, _ in dataloader:
        for s in range(0, inp.shape[1], seqlen):
            calib.append(inp[:, s:s + seqlen])
    calib = calib[:128]
    run_awq(model=model, enc=None, w_bit=3, q_config=q_config, n_samples=len(calib), seqlen=seqlen,
            auto_scale=True, mse_range=True, calib_data=calib)
    tot, nb = 0.0, 0
    for i, layer in enumerate(get_blocks(model)):
        for n, m in get_named_linears(layer).items():
            b = bit_map[f"{i}.{n}"]
            m.cuda()
            m.weight.data = pseudo_quantize_tensor(m.weight.data, n_bit=b, **q_config)
            m.cpu()
            tot += (b + 32 / groupsize) * m.weight.numel()
            nb += m.weight.numel()
    return {"avg_effective_bits": tot / nb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--arms", nargs="+", default=list(ARM_CFGS), choices=list(ARM_CFGS))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out_path = RESULTS / f"rivals_cascade_b{BUDGET}_s{SEED}{args.tag}.json"
    CKPT.mkdir(exist_ok=True)
    bit_map = next(x["bit_map"] for x in json.loads((RESULTS / "rd_alloc.json").read_text())
                   if x["variant"] == "kfac" and x["budget"] == BUDGET)
    set_seed(SEED)
    dataloader, testenc = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    tokw = None
    if USES_TOKW & set(args.arms):
        from token_weights import compute_token_weights
        with torch.enable_grad():
            tokw = compute_token_weights(dataloader, 128, DEV, seed=SEED)
    result = json.loads(out_path.read_text()) if out_path.exists() else {}
    result.update({"model": "facebook/opt-125m", "budget": BUDGET, "seed": SEED, "eps": args.eps,
                   "arm_cfgs": ARM_CFGS, "bit_map": bit_map})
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
        if name in arms:
            print("ya está, se saltea:", name, flush=True)
            continue
        set_seed(SEED)
        model = get_opt("facebook/opt-125m")
        cfg = ARM_CFGS[arm]
        if cfg.get("awq"):
            if k > 0:
                perturb_model(model, args.eps, k)
            out = run_awq_map(model, bit_map, cfg["groupsize"], dataloader)
        else:
            kw = {"perturb": (args.eps, k)} if k > 0 else {}
            out = run_compression_mode(model, dataloader, DEV, nsamples=128, bit_map=bit_map,
                                       token_weights=tokw if arm in USES_TOKW else None,
                                       checkpoint=str(CKPT / f"rivals_{name.replace('#', '_')}.pt"),
                                       **kw, **dict(cfg, cross_seed=SEED + 21))
        model = model.to(DEV).eval()
        with torch.no_grad():
            arms[name] = {"git": GIT, "bits": out["avg_effective_bits"], "kl_val": kl_val(model, ref_lp, batches),
                          "ppl_val": evaluate_ppl(model, valenc, DEV), "ppl_test": evaluate_ppl(model, testenc, DEV)}
        print(name, arms[name], flush=True)
        result["arms"] = arms
        out_path.write_text(json.dumps(result, indent=2))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
