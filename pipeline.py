#!/usr/bin/env python3
"""
Pipeline central de compresión y evaluación (Exp 43):
Contiene la lógica de ejecución capa por capa sobre OPT, recolección de Hessianas,
aplicación de los modos de cuantización/descomposición de engine.py y cómputo de PPL.
"""
from __future__ import annotations
import determinism  # noqa: F401  (modo determinista antes de usar la GPU)
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import statistics
import copy

import torch
import torch.nn as nn
from transformers import OPTForCausalLM

CURRENT_DIR = Path(__file__).resolve().parent
REPO_DIR = CURRENT_DIR / "vendor" / "gptq"
COMMON_DIR = CURRENT_DIR / "common"

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from data_loader import get_wikitext2, set_seed
from engine import BipartiteQuantEngine, compute_effective_bits_bipartite, index_entropy
from tube import tube_compress
from srr import srr_compress

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def find_sublayers(module: nn.Module, layers=(nn.Linear,)) -> Dict[str, nn.Linear]:
    res = {}
    for name, layer in module.named_modules():
        if isinstance(layer, layers):
            res[name] = layer
    return res


def cross_layer_B(ref, lins, W0, cur_W, targets, batches, dev, seed, seqlen, tokens: bool = False):
    """B_l = E_t[A_t g_t x_t^T] para las capas objetivo, con A_t = sum_k g_k^T (W_k - W0_k) x_k sobre las capas ya
    comprimidas (cur_W), g y x del modelo original (ref, float32) con etiquetas muestreadas. Paso 6 de la derivación.
    tokens=True agrega por capa objetivo la muestra por token: "X" (T x n, fp16), "G" (T x m, fp16) y "A" (T, fp32),
    lo que necesita la alternancia con Fisher por token (alternate.py, alt_fisher)."""
    E = {k: w.to(dev).float() - W0[k] for k, w in cur_W.items()}
    keys = set(E) | set(targets)
    xs, gs = {}, {}

    def hook(key):
        def acc(g):
            gs[key] = g.reshape(-1, g.shape[-1]).detach().float()

        def f(mod, inp, out):
            xs[key] = inp[0].reshape(-1, inp[0].shape[-1]).detach().float()
            out.register_hook(acc)
        return f
    hs = [lins[k].register_forward_hook(hook(k)) for k in keys]
    gen = torch.Generator(device=dev).manual_seed(seed)
    B = {t: torch.zeros_like(W0[t]) for t in targets}
    sg = {t: 0.0 for t in targets}
    tok = {t: {"X": [], "G": [], "A": []} for t in targets} if tokens else None
    n = 0
    for batch in batches:
        ids = batch[0].to(dev)
        ref.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = ref(ids).logits.float().reshape(-1, ref.config.vocab_size)
            with torch.no_grad():
                y = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).flatten()
            torch.nn.functional.cross_entropy(logits, y, reduction="sum").backward()
        with torch.no_grad():
            A = torch.zeros(ids.numel(), device=dev)
            for k in E:
                A += (gs[k] * (xs[k] @ E[k].t())).sum(1)
            for t in targets:
                B[t] += (A[:, None] * gs[t]).t() @ xs[t]
                sg[t] += float(gs[t].pow(2).sum())
                if tokens:
                    tok[t]["X"].append(xs[t].half())
                    tok[t]["G"].append(gs[t].half())
                    tok[t]["A"].append(A.clone())
            n += ids.numel()
        xs.clear()
        gs.clear()
    for h in hs:
        h.remove()
    ref.zero_grad(set_to_none=True)
    out = {t: {"B": B[t] / n, "s_g": sg[t] / n, "seqlen": seqlen} for t in targets}
    if tokens:
        for t in targets:
            out[t].update({k: torch.cat(v, 0) for k, v in tok[t].items()})
    return out


def get_opt(model_id: str = "facebook/opt-125m"):
    def skip(*args, **kwargs):
        pass
    torch.nn.init.kaiming_uniform_ = skip  # type: ignore
    torch.nn.init.uniform_ = skip  # type: ignore
    torch.nn.init.normal_ = skip  # type: ignore
    model = OPTForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16)
    model.seqlen = model.config.max_position_embeddings  # type: ignore
    return model


@torch.no_grad()
def evaluate_ppl(model, testenc, dev) -> float:
    print("Evaluando perplejidad en WikiText-2...")
    model.eval()
    testenc = testenc.input_ids.to(dev)
    nsamples = testenc.numel() // model.seqlen
    model = model.to(dev)

    nlls = []
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)].to(dev)
        lm_logits = model(batch).logits
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)

    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    return float(ppl.item())


@torch.no_grad()
def run_compression_mode(
    model,
    dataloader,
    dev,
    mode: str,
    rho: Optional[float] = None,
    kappa: Optional[float] = None,
    r: int = 64,
    sparsity: float = 0.05,
    u_bits: int = 4,
    v_bits: int = 4,
    s_bits: int = 8,
    wbits: int = 3,
    groupsize: int = 64,
    iterations: int = 30,
    nsamples: int = 128,
    l_bits: int = 16,
    scale_dim_l: str = "col",
    l_quant: str = "minmax",
    s_struct: str = "unstructured",
    s_val_bits: int = 16,
    s_index: str = "csr",
    s_cols: int = 0,
    alloc_candidates: str = "Q+S",
    per_column_uv: bool = False,
    use_qslr_quantizer: bool = True,
    bit_map: Optional[Dict[str, int]] = None,
    alpha_min: Optional[float] = None,
    shift_gamma: float = 0.0,
    option_map: Optional[Dict[str, Dict[str, Any]]] = None,
    options: Optional[List[Dict[str, Any]]] = None,
    quantizer: str = "gptq",
    grid: str = "search",
    token_weights: Optional[Dict[Any, torch.Tensor]] = None,
    true_sequential: bool = False,
    cross_layer: bool = False,
    cross_nseq: int = 32,
    cross_seed: int = 0,
    alt_rounds: int = 0,
    alt_fisher: str = "",
    perturb: Optional[Tuple[float, int]] = None,
    checkpoint: Optional[str] = None,
    joint: str = "",
    joint_variants: Optional[list] = None,
) -> Dict[str, Any]:
    # Firma de la corrida para el punto de control: todos los argumentos, el commit y una huella de los datos
    _sig = {k: v for k, v in locals().items() if k not in ("model", "dataloader", "dev", "token_weights", "checkpoint")}
    print(f"\n=======================================================")
    print(f" Ejecutando modo: {mode}")
    print(f" rho={rho}, kappa={kappa}, r={r}, sp={sparsity}, u_bits={u_bits}, s_bits={s_bits}, wbits={wbits}, l_bits={l_bits}, groupsize={groupsize}")
    print(f"=======================================================")

    # Resolver 0.50 y 0.30 solo para OATS, QSLR y 3BASiL si llegan como None
    rho_eff = 0.50 if rho is None else rho
    kappa_eff = 0.30 if kappa is None else kappa

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.decoder.layers

    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
    if hasattr(model.model.decoder, "project_out") and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.to(dev)
    if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev)
    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader[:nsamples]:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
    if hasattr(model.model.decoder, "project_out") and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.cpu()
    if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    fp_inps = inps.clone() if shift_gamma else None
    fp_outs = torch.zeros_like(inps) if shift_gamma else None
    attention_mask = cache["attention_mask"]

    total_bits_weighted = 0.0
    total_bits_bitmap_weighted = 0.0
    total_bits_csr_weighted = 0.0
    total_bits_paper_weighted = 0.0
    total_err_weighted = 0.0
    total_params = 0

    layer_stats = []

    if cross_layer or alt_fisher:
        # Modelo original en float32 para el término entre capas (g y x del original; ver cross_layer_B)
        cross_ref = copy.deepcopy(model).float().to(dev).eval()
        cross_ref.config.use_cache = False
        cross_lins = {(bi, n): l for bi, b in enumerate(cross_ref.model.decoder.layers)
                      for n, l in find_sublayers(b).items()}
        cross_W0 = {k: l.weight.data.clone() for k, l in cross_lins.items()}

    # Punto de control por bloque (checkpoint=ruta): al terminar cada bloque guarda los pesos de los bloques hechos,
    # las entradas del siguiente y las estadísticas; si la ruta existe y la firma coincide, la corrida sigue desde
    # ahí con el mismo estado que tendría sin haberse cortado. Se borra al terminar. La firma incluye un hash del
    # código que interviene (provenance.code_hash), no el commit. Si no coincide, el archivo viejo no se pisa: se
    # renombra a .stale y se informa qué claves difieren.
    start_block = 0
    if checkpoint:
        from provenance import code_hash
        tw0 = next(iter(token_weights.values())) if token_weights else None
        _sig.update(code=code_hash(), model=getattr(model.config, "_name_or_path", ""), n_blocks=len(layers),
                    data=[len(dataloader), int(dataloader[0][0].sum())],
                    tokw=None if tw0 is None else [len(token_weights), float(torch.as_tensor(tw0[0]).double().sum())])
        sig = json.dumps(_sig, sort_keys=True, default=str)
        if os.path.exists(checkpoint):
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if ck["sig"] == sig:
                start_block = ck["next"]
                for bi in range(start_block):
                    layers[bi].load_state_dict(ck["layers"][bi])
                inps = ck["inps"].to(dev)
                if shift_gamma:
                    fp_inps = ck["fp_inps"].to(dev)
                layer_stats = ck["layer_stats"]
                (total_bits_weighted, total_bits_bitmap_weighted, total_bits_csr_weighted,
                 total_bits_paper_weighted, total_err_weighted, total_params) = ck["totals"]
                # Estado de los generadores al cerrar el último bloque (la inicialización de L los consume)
                import random as _random
                import numpy as _np
                torch.set_rng_state(ck["rng"]["torch"])
                torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
                _np.random.set_state(ck["rng"]["numpy"])
                _random.setstate(ck["rng"]["python"])
                print(f"[checkpoint] se retoma desde el bloque {start_block}: {checkpoint}", flush=True)
            else:
                try:
                    a_, b_ = json.loads(ck["sig"]), json.loads(sig)
                    diff_ = sorted(k_ for k_ in set(a_) | set(b_) if a_.get(k_) != b_.get(k_))
                except Exception:
                    diff_ = ["?"]
                stale = f"{checkpoint}.stale-{int(time.time())}"
                os.replace(checkpoint, stale)
                print(f"[checkpoint] la firma no coincide en {diff_}; se empieza de cero y el archivo viejo queda en "
                      f"{stale}", flush=True)
            del ck

    for i in range(start_block, len(layers)):
        layer = layers[i].to(dev)
        subset = find_sublayers(layer)
        if true_sequential:
            # Calibración en orden dentro del bloque: cada grupo se arma con las entradas que dejan los grupos
            # anteriores ya comprimidos (si no, con shift_gamma la corrección de out_proj y fc2 se suma a la de
            # q/k/v y fc1 y corrige dos veces el mismo error).
            kinds = (("q_proj", "k_proj", "v_proj"), ("out_proj",), ("fc1",), ("fc2",))
            groups = [[n for n in subset if n.split(".")[-1] in k] for k in kinds]
            groups = [g for g in groups if g]
            assert sorted(sum(groups, [])) == sorted(subset), list(subset)
        else:
            groups = [list(subset)]
        if shift_gamma:
            # Flujo original en paralelo: copia sin cuantizar del bloque, hecha antes de comprimir ningún grupo
            fp_layer = copy.deepcopy(layer)
        full_subset = subset
        for group in groups:
            subset = {n: full_subset[n] for n in group}
            engines = {name: BipartiteQuantEngine(subset[name]) for name in subset}
            if perturb is not None:
                # Perturbación mínima de W (eps relativo al desvío de la matriz, semilla por realización) para medir
                # la sensibilidad del resultado en cascada (cascade_noise.py). No toca los pesos del modelo.
                eps_p, seed_p = perturb
                for name in subset:
                    e_p = engines[name]
                    gen_p = torch.Generator(device=e_p.W_orig.device).manual_seed(seed_p * 100003 + i * 16 + sorted(full_subset).index(name))
                    e_p.W_orig = e_p.W_orig + eps_p * e_p.W_orig.std() * torch.randn(
                        e_p.W_orig.shape, generator=gen_p, device=e_p.W_orig.device)

            cur_j = {"j": 0}

            def add_batch(name):
                def tmp(_, inp, out):
                    x = inp[0].data
                    if token_weights is not None:
                        # H_w = sum_t w_t x_t x_t^T: cada token pesa según su gradiente (token_weights.py)
                        wj = token_weights[(i, name)][cur_j["j"]].to(x.device, x.dtype)
                        x = x * wj.sqrt().reshape(1, -1, 1)
                    engines[name].add_batch(x, out.data)
                return tmp

            handles = [subset[name].register_forward_hook(add_batch(name)) for name in subset]
            if shift_gamma:
                # Flujo original en paralelo: x_fp entra a la copia sin cuantizar del bloque
                fp_subset = find_sublayers(fp_layer)
                x_fp: Dict[str, torch.Tensor] = {}

                def keep_fp(name):
                    def tmp(_, inp, out):
                        x_fp[name] = inp[0].data
                    return tmp

                def cross(name):
                    def tmp(_, inp, out):
                        x, xf = inp[0].data, x_fp[name]
                        if token_weights is not None:
                            # C_w = sum_t w_t (x_fp - x) x^T, consistente con H_w
                            sw = token_weights[(i, name)][cur_j["j"]].to(x.device, x.dtype).sqrt().reshape(1, -1, 1)
                            x, xf = x * sw, xf * sw
                        engines[name].add_cross(x, xf)
                    return tmp

                handles += [fp_subset[name].register_forward_hook(keep_fp(name)) for name in fp_subset]
                handles += [subset[name].register_forward_hook(cross(name)) for name in subset]
            for j in range(nsamples):
                cur_j["j"] = j
                if shift_gamma:
                    fp_outs[j] = fp_layer(fp_inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
            for h in handles:
                h.remove()
            if shift_gamma:
                for name in subset:
                    engines[name].apply_gradient_shift(shift_gamma)
            if cross_layer or alt_fisher:
                done = [(bi, n) for bi in range(i) for n in find_sublayers(layers[bi])]
                done += [(i, n) for n in full_subset if n not in subset and groups.index(
                    next(g for g in groups if n in g)) < groups.index(group)]
                cur_W = {k: dict(find_sublayers(layers[k[0]]))[k[1]].weight.data for k in done}
                Bs = cross_layer_B(cross_ref, cross_lins, cross_W0, cur_W, [(i, n) for n in subset],
                                   dataloader[:cross_nseq], dev, cross_seed, model.seqlen, tokens=bool(alt_fisher))
                for name in subset:
                    if cross_layer:
                        engines[name].cross = Bs[(i, name)]
                    if alt_fisher:
                        # Muestra por token para la alternancia; "cross" usa A_t, "token" lo pone en cero
                        b_ = Bs[(i, name)]
                        engines[name].alt_tokens = {"X": b_["X"], "G": b_["G"],
                                                    "A": b_["A"] if alt_fisher == "cross" else torch.zeros_like(b_["A"])}
                del Bs

            for name in subset:
                eng = engines[name]
                if mode == "oats_fp16_wanda":
                    res = eng.run_oats_fp16(rho=rho_eff, kappa=kappa_eff, iterations=iterations, use_cholesky=False)
                elif mode == "oats_fp16_cholesky":
                    res = eng.run_oats_fp16(rho=rho_eff, kappa=kappa_eff, iterations=iterations, use_cholesky=True)
                elif mode == "oats_quantized_qslr":
                    res = eng.run_oats_quantized_sequential(
                        rho=rho_eff, kappa=kappa_eff, u_bits=u_bits, v_bits=v_bits, s_bits=s_bits,
                        groupsize=groupsize, iterations=iterations, per_column_uv=per_column_uv
                    )
                elif mode == "bipartite_bcd_quantized":
                    res = eng.run_bipartite_bcd_quantized(
                        r=r, sparsity=sparsity, rho=rho, kappa=kappa,
                        u_bits=u_bits, v_bits=v_bits, s_bits=s_bits,
                        groupsize=groupsize, cycles=max(2, iterations // 5),
                        use_qslr_quantizer=use_qslr_quantizer, per_column_uv=per_column_uv
                    )
                elif mode == "3basil_fp16":
                    res = eng.run_3basil_fp16(
                        rho_budget=rho_eff, kappa=kappa_eff, iterations=iterations
                    )
                elif mode == "gptq":
                    res = eng.run_gptq(
                        wbits=wbits,
                        groupsize=groupsize
                    )
                elif mode == "triad_quant_only":
                    res = eng.run_triad_quant_only(
                        wbits=wbits,
                        groupsize=groupsize,
                        alpha_min=0.70 if alpha_min is None else alpha_min
                    )
                elif mode == "q_bitmap":
                    # Q sola con b por matriz; clave "<bloque>.<sublayer>"
                    if quantizer.startswith("admm"):
                        res = eng.run_admmq(wbits=bit_map[f"{i}.{name}"], groupsize=groupsize,
                                            scale="hessian" if quantizer == "admm_h" else "admm")
                    else:
                        res = eng.run_triad_quant_only(
                            wbits=bit_map[f"{i}.{name}"],
                            groupsize=groupsize
                        )
                elif mode == "tube":
                    # bit_map opcional: b por matriz; option_map: (b, r, sparsity y, opcional, grupo g) por matriz.
                    # Clave "<bloque>.<sublayer>"
                    key = f"{i}.{name}"
                    opt_l = option_map[key] if option_map else {}
                    res = tube_compress(
                        eng, wbits=opt_l.get("wbits", bit_map[key] if bit_map else wbits),
                        rank=opt_l.get("r", r), sparsity=opt_l.get("sparsity", sparsity),
                        groupsize=opt_l.get("g", groupsize),
                        l_bits=l_bits, s_val_bits=s_val_bits, s_index=s_index,
                        scale_dim_l=scale_dim_l,
                        alpha_min=0.40 if alpha_min is None else alpha_min,
                        quantizer=quantizer, grid=grid, cross=getattr(eng, "cross", None),
                        alt_rounds=alt_rounds, alt_tokens=getattr(eng, "alt_tokens", None), joint=joint,
                        joint_variants=joint_variants,
                    )
                elif mode == "srr":
                    # Rival SRR (arXiv 2602.02001): L1 antes de Q y L2 sobre el error; b por matriz
                    res = srr_compress(eng, wbits=bit_map[f"{i}.{name}"] if bit_map else wbits, rank=r,
                                       groupsize=groupsize, l_bits=l_bits, scale_dim_l=scale_dim_l,
                                       alpha_min=0.70 if alpha_min is None else alpha_min, quantizer=quantizer)
                elif mode == "tube_options":
                    # Mide error y bits del tubo para cada opción; aplica la opción "base"
                    key = f"{i}.{name}"
                    b0 = bit_map[key] if bit_map else wbits
                    measured, res = [], None
                    # Con alt_fisher (muestra por token del original): costo K-FAC tr(A E H E^T) y Fisher exacta
                    # en la muestra, además del error funcional en H_w (fisher_alloc.py)
                    tok_l = getattr(eng, "alt_tokens", None)
                    if tok_l is not None:
                        from alternate import kfac_stats, kfac_obj, fisher_obj
                        tok_l = {k_: v_.to(dev) for k_, v_ in tok_l.items()}
                        A_l, H_l = kfac_stats(tok_l)
                    for opt_l in options:
                        wb = b0 + opt_l["db"]
                        if wb < 2 or wb > 8:
                            continue
                        out_l = tube_compress(
                            eng, wbits=wb, rank=opt_l["r"], sparsity=opt_l["sparsity"],
                            groupsize=opt_l.get("g", groupsize), l_bits=l_bits, s_val_bits=s_val_bits,
                            s_index=s_index, scale_dim_l=scale_dim_l,
                            alpha_min=0.70 if alpha_min is None else alpha_min,
                            quantizer=quantizer, grid=grid,
                        )
                        m_l = {"wbits": wb, "r": opt_l["r"], "sparsity": opt_l["sparsity"],
                               "g": opt_l.get("g", groupsize),
                               "err": out_l["functional_error"], "bits": out_l["bits"]}
                        if tok_l is not None:
                            E_l = out_l["W_approx"].to(eng.W_orig) - eng.W_orig
                            m_l["kfac"] = kfac_obj(E_l, A_l, H_l)
                            m_l["fisher"] = fisher_obj(E_l, tok_l)
                        measured.append(m_l)
                        if opt_l.get("base"):
                            res = out_l
                    res["options"] = measured
                    if tok_l is not None:
                        del A_l, H_l, tok_l
                elif mode == "qls_triad":
                    res = eng.run_qls_triad(
                        wbits=wbits,
                        rank=r,
                        sparsity=sparsity,
                        groupsize=groupsize,
                        cycles=2,
                        l_bits=l_bits,
                        scale_dim_l=scale_dim_l,
                        l_quant=l_quant,
                        s_struct=s_struct,
                        s_val_bits=s_val_bits,
                        s_index=s_index,
                        s_cols=s_cols
                    )
                elif mode == "triad_alloc":
                    res = eng.run_triad_alloc(
                        wbits=wbits,
                        groupsize=groupsize,
                        candidates=alloc_candidates,
                        rank=r,
                        sparsity=sparsity,
                        cycles=2,
                        l_bits=l_bits,
                        scale_dim_l=scale_dim_l,
                        l_quant=l_quant,
                        s_struct=s_struct,
                        s_val_bits=s_val_bits,
                        s_index=s_index,
                        s_cols=s_cols
                    )
                else:
                    raise ValueError(f"Modo desconocido: {mode}")

                subset[name].weight.data = res["W_approx"].half()
                _numel = subset[name].weight.numel()
                paper_b = res.get("effective_bits_paper") if res.get("effective_bits_paper") is not None else res.get("bits_paper")
                stat_entry = {
                    "layer_idx": i,
                    "layer_name": name,
                    "numel": _numel,
                    "functional_error": res["functional_error"],
                    "effective_bits": res["effective_bits"],
                    "effective_bits_bitmap": res.get("effective_bits_bitmap"),
                    "effective_bits_csr": res.get("effective_bits_csr"),
                    "effective_bits_paper": paper_b,
                }
                if "options" in res:
                    stat_entry["options"] = res["options"]
                if res.get("Q_idx") is not None:
                    stat_entry["entropy"] = index_entropy(res["Q_idx"], res["Q_zero"], res["groupsize"])
                    stat_entry["wbits"] = res["wbits"]
                if "diagnostics" in res:
                    stat_entry.update(res["diagnostics"])
                layer_stats.append(stat_entry)

                total_bits_weighted += res["effective_bits"] * _numel
                if res.get("effective_bits_bitmap") is not None:
                    total_bits_bitmap_weighted += res["effective_bits_bitmap"] * _numel
                if res.get("effective_bits_csr") is not None:
                    total_bits_csr_weighted += res["effective_bits_csr"] * _numel
                if paper_b is not None:
                    total_bits_paper_weighted += paper_b * _numel
                total_err_weighted += res["functional_error"] * _numel
                total_params += _numel
        subset = full_subset

        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps
        if shift_gamma:
            del fp_layer
            fp_inps, fp_outs = fp_outs, fp_inps
        if checkpoint:
            os.makedirs(os.path.dirname(checkpoint) or ".", exist_ok=True)
            import random as _random
            import numpy as _np
            torch.save({"sig": sig, "next": i + 1,
                        "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                                "numpy": _np.random.get_state(), "python": _random.getstate()}, "inps": inps.cpu(), "fp_inps": fp_inps.cpu() if shift_gamma else None,
                        "layers": [layers[bi].state_dict() for bi in range(i + 1)], "layer_stats": layer_stats,
                        "totals": (total_bits_weighted, total_bits_bitmap_weighted, total_bits_csr_weighted,
                                   total_bits_paper_weighted, total_err_weighted, total_params)}, checkpoint + ".tmp")
            os.replace(checkpoint + ".tmp", checkpoint)

    if checkpoint and os.path.exists(checkpoint):
        os.remove(checkpoint)
    model.config.use_cache = use_cache
    avg_bits = float(total_bits_weighted / total_params)
    avg_bits_bmp = float(total_bits_bitmap_weighted / total_params) if total_bits_bitmap_weighted > 0 else None
    avg_bits_csr = float(total_bits_csr_weighted / total_params) if total_bits_csr_weighted > 0 else None
    avg_bits_paper = float(total_bits_paper_weighted / total_params) if total_bits_paper_weighted > 0 else None
    avg_err = float(total_err_weighted / total_params)

    last_diag = next(
        (s for s in reversed(layer_stats) if s.get("loss_decomp_oats") is not None),
        {}
    )

    diag_entries = [s for s in layer_stats if s.get("loss_decomp_oats") is not None]
    if diag_entries:
        r1_list = []
        r2_list = []
        rel_errs = []
        for s in diag_entries:
            ql = s.get("loss_quant_L", 0.0) or 0.0
            qs = s.get("loss_quant_S", 0.0) or 0.0
            denom_ls = ql + qs
            decomp = s.get("loss_decomp_oats", 0.0) or 0.0
            cross = s.get("cross_LS", 0.0) or 0.0
            closure = s.get("closure_rel_err", 0.0) or 0.0
            rel_errs.append(closure)
            if denom_ls > 1e-12:
                r1_list.append(cross / denom_ls)
            if decomp > 1e-12:
                r2_list.append(denom_ls / decomp)
        diag_summary = {
            "cross_over_quant_median": statistics.median(r1_list) if r1_list else None,
            "cross_over_quant_max": max(r1_list, key=abs) if r1_list else None,
            "quant_over_decomp_median": statistics.median(r2_list) if r2_list else None,
            "closure_rel_err_max": max(rel_errs) if rel_errs else None,
        }
    else:
        diag_summary = {}

    alloc_summary = None
    alloc_entries = [s for s in layer_stats if s.get("alloc_choice") is not None]
    if alloc_entries:
        P = sum(s["numel"] for s in alloc_entries)
        counts: Dict[str, int] = {}
        by_type: Dict[str, Dict[str, int]] = {}
        for s in alloc_entries:
            c = s["alloc_choice"]
            counts[c] = counts.get(c, 0) + 1
            t = by_type.setdefault(s["layer_name"], {})
            t[c] = t.get(c, 0) + 1
        alloc_summary = {
            "choices": counts,
            "choices_by_type": by_type,
            "pred_delta_bits": sum(s["alloc_delta_bits"] * s["numel"] for s in alloc_entries) / P,
        }
        print(f"[ALLOC] elecciones: {counts} | Δbits predicho (ponderado): {alloc_summary['pred_delta_bits']:+.4f}")

    return {
        "mode": mode,
        "alloc_summary": alloc_summary,
        "avg_effective_bits": avg_bits,
        "avg_effective_bits_bitmap": avg_bits_bmp,
        "avg_effective_bits_csr": avg_bits_csr,
        "avg_effective_bits_paper": avg_bits_paper,
        "avg_functional_error": avg_err,
        "diagnostics": last_diag,
        "diagnostics_summary": diag_summary,
        "layer_stats": layer_stats
    }