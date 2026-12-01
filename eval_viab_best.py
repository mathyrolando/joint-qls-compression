#!/usr/bin/env python3
"""
PPL val y test de las cascadas base guardadas por viab_best.py (checkpoints/viab_best_{best,ref}.pt), sin vía B
(sus pesos no se guardaron). Carga st[k]["W"] en OPT-125M y mide KL val (control: igual a la guardada), PPL val y test.
Uso (desde la raíz del repositorio): python eval_viab_best.py   ->  results/eval_viab_best_b3.0_s42.json
"""
import json
from pathlib import Path
import torch
from pipeline import DEV, evaluate_ppl, get_opt, find_sublayers
from data_loader import get_wikitext2, set_seed
from test_shift import get_wikitext2_val
from cascade_fisher import kl_val, N_EVAL
from provenance import GIT

LAB = Path(__file__).resolve().parent
OUT = LAB / "results" / "eval_viab_best_b3.0_s42.json"
SEED, SEQ = 42, 2048


def main():
    set_seed(SEED)
    _, testenc = get_wikitext2(nsamples=128, seed=SEED, model="facebook/opt-125m")
    valenc = get_wikitext2_val("facebook/opt-125m")
    batches = [valenc.input_ids[:, i * SEQ:(i + 1) * SEQ].to(DEV) for i in range(N_EVAL)]
    with torch.no_grad():
        orig = get_opt("facebook/opt-125m").to(DEV).eval()
        ref_lp = [torch.log_softmax(orig(b).logits.float(), -1).half().cpu() for b in batches]
        del orig
    torch.cuda.empty_cache()
    res = {"git": GIT, "arms": {}}
    for arm in ("best", "ref"):
        S = torch.load(LAB / "checkpoints" / f"viab_best_{arm}.pt", weights_only=False)
        qm = get_opt("facebook/opt-125m").to(DEV).eval()
        lin = {f"{i}.{n}": l for i, layer in enumerate(qm.model.decoder.layers) for n, l in find_sublayers(layer).items()}
        assert set(S["st"]) == set(lin)
        for k, v in S["st"].items():
            lin[k].weight.data.copy_(v["W"].to(DEV).half())
        with torch.no_grad():
            r = {"bits": S["bits"], "kl_val_saved": S["kl_val"], "kl_val": kl_val(qm, ref_lp, batches),
                 "ppl_val": evaluate_ppl(qm, valenc, DEV), "ppl_test": evaluate_ppl(qm, testenc, DEV),
                 "git_state": S["git"]}
        res["arms"][arm] = r
        print(arm, r, flush=True)
        del qm, S
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
