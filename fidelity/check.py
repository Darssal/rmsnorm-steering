"""Compare the pilot's cached, batched decode with an unpadded official HF eager full forward."""
import argparse
import gc
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import tokenizers
import torch
import transformers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
import run as production

PICK = [0, 17, 41]
DOSES = [0.0, -0.001, 0.001, 0.25, 1.5]
TOL_LOGIT = 0.005
TOL_LOCAL = 0.00002


def validate_files(cache, model_id):
    entries = json.loads((HERE.parent / "models" / "inputs.json").read_text())
    checked = {}
    for entry in entries:
        if entry["file"].split("/")[0] != model_id:
            continue
        with (cache / entry["file"]).open("rb") as stream:
            got = hashlib.file_digest(stream, "sha256").hexdigest()
        assert got == entry["sha256"], entry["file"]
        checked[entry["file"]] = {"sha256": got, "url": entry["url"]}
    return checked


def model_load(root, attention):
    model = AutoModelForCausalLM.from_pretrained(
        root, torch_dtype=torch.float32, attn_implementation=attention, local_files_only=True
    ).eval()
    assert all(p.dtype == torch.float32 for p in model.parameters())
    return model


def inputs(cache, model_id):
    data = {}
    root = cache / model_id
    raw = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
    hf = PreTrainedTokenizerFast(tokenizer_file=str(root / "tokenizer.json"))
    for task, (pre, suffix, pos, neg) in production.TASKS.items():
        arrays = np.load(cache / "measured" / model_id / task / "vectors.npz")
        selected = production.select(cache, task)
        items = []
        for k in PICK:
            row = int(arrays["test"][k])
            role, digest, text, _ = selected[row]
            assert role == "test" and digest == str(arrays["id"][row])
            encode = lambda s: raw.encode(s, add_special_tokens=False).ids
            pilot_ids = encode(pre + text)[:40] + encode(suffix)
            ids = hf.encode(pre + text, add_special_tokens=False)[:40] + hf.encode(suffix, add_special_tokens=False)
            assert pilot_ids == ids
            items.append({"ids": ids, "doc": digest, "row": row, "test_index": k})
        pair = [hf.encode(s, add_special_tokens=False) for s in [pos, neg]]
        assert all(len(p) == 1 for p in pair)
        data[task] = {
            "items": items, "v": torch.from_numpy(arrays["v"].astype("float32")),
            "w": arrays["w"], "gamma": arrays["gamma"], "column": {t:i for i,t in enumerate(arrays["t"])},
            "gaps": arrays["gap"][PICK], "local": arrays["local"][PICK],
            "lengths": np.linalg.norm(arrays["h"][arrays["test"][PICK]].astype("float64"), axis=1),
            "labels": [p[0] for p in pair], "layer": int(arrays["layer"])
        }
        arrays.close()
    return data


def calc_production(model, d):
    """Mirror the production optimization and reconstruct the entire LM-head output."""
    tok, mask, pos = production.padded([i["ids"] for i in d["items"]])
    prefix = model.model(input_ids=tok[:,:-1], attention_mask=mask[:,:-1], position_ids=pos[:,:-1],
                         use_cache=True).past_key_values
    block = model.model.layers[d["layer"]]
    lengths = torch.tensor(d["lengths"], dtype=torch.float32)
    label_pos, label_neg = d["labels"]
    head_difference = model.lm_head.weight[label_pos] - model.lm_head.weight[label_neg]
    records = {}
    for dose in DOSES:
        def edit(module, args):
            return (args[0] + dose*lengths[:,None,None]*d["v"][None,None,:], *args[1:])
        with block.register_forward_pre_hook(edit):
            result = model.model(input_ids=tok[:,-1:], attention_mask=mask, position_ids=pos[:,-1:],
                                 past_key_values=prefix, use_cache=True)
        state = result.last_hidden_state[:, -1, :]
        records[dose] = (model.lm_head(state).cpu().numpy(), (state @ head_difference).cpu().numpy())
        prefix.crop(tok.shape[1]-1)
    return records


def calc_reference(model, d, cached):
    """Official CausalLM eager path. Per-item forward has no padding or KV cache and computes all logits."""
    checks = []
    block = model.model.layers[d["layer"]]
    label_pos, label_neg = d["labels"]
    for j, item in enumerate(d["items"]):
        ids = torch.tensor(item["ids"])[None,:]
        captured = {}
        def capture_r(module, args):
            captured["r"] = np.linalg.norm(args[0][0,-1].numpy().astype("float64"))
        with block.register_forward_pre_hook(capture_r):
            model(input_ids=ids, use_cache=False)
        for dose in DOSES:
            def edit(module, args):
                altered = args[0].clone()
                altered[0,-1] += float(captured["r"]*dose)*d["v"]
                return (altered, *args[1:])
            def capture_norm(module, args, output):
                z = output[0,-1].numpy().astype("float64")
                captured["local"] = float(z @ d["w"] / (np.sqrt(len(z))*np.linalg.norm(d["gamma"]*d["w"])))
            with block.register_forward_pre_hook(edit), block.input_layernorm.register_forward_hook(capture_norm):
                prediction = model(input_ids=ids, use_cache=False)
            logits = prediction.logits[0,-1].numpy()
            gap = float(logits[label_pos] - logits[label_neg])
            candidate_logits, candidate_gaps = cached[dose]
            delta = candidate_logits[j] - logits
            col = d["column"][dose]
            checks.append({
                "digest": item["doc"], "test_index": item["test_index"], "token_count": int(ids.numel()),
                "dose": dose, "vocab_size": len(logits), "max_abs_logit_error": float(np.max(np.abs(delta))),
                "rms_logit_error": float(np.sqrt(np.mean(delta.astype("float64")**2))),
                "top1_equal": bool(np.argmax(candidate_logits[j]) == np.argmax(logits)),
                "candidate_gap": float(candidate_gaps[j]), "eager_gap": gap,
                "pilot_gap": float(d["gaps"][j,col]), "pilot_local": float(d["local"][j,col]),
                "eager_local": captured["local"], "norm_input_abs_error": abs(float(d["lengths"][j])-captured["r"])
            })
    return checks


@torch.inference_mode()
def validate(cache, model_id):
    files = validate_files(cache, model_id)
    data = inputs(cache, model_id)
    candidate = model_load(cache / model_id, "sdpa")
    family = type(candidate).__name__
    cached = {task:calc_production(candidate, d) for task,d in data.items()}
    del candidate
    gc.collect()
    reference = model_load(cache / model_id, "eager")
    cells = {task:calc_reference(reference, d, cached[task]) for task,d in data.items()}
    slopes = []
    for task, rows in cells.items():
        for sample in PICK:
            subset = {r["dose"]:r for r in rows if r["test_index"] == sample}
            p = (subset[.001]["pilot_gap"]-subset[-.001]["pilot_gap"])/.002
            r = (subset[.001]["eager_gap"]-subset[-.001]["eager_gap"])/.002
            slopes.append({"task":task, "test_index":sample, "pilot_slope":p, "eager_slope":r,
                           "sign_matches":bool(np.sign(p)==np.sign(r)), "absolute_error":abs(p-r)})
    records = sum(cells.values(), [])
    summary = {
        "comparisons": len(records), "full_vocab_entries":sum(r["vocab_size"] for r in records),
        "worst_full_vocab_logit_error": max(r["max_abs_logit_error"] for r in records),
        "worst_pilot_vs_eager_gap_error": max(abs(r["pilot_gap"]-r["eager_gap"]) for r in records),
        "worst_pilot_vs_eager_local_error": max(abs(r["pilot_local"]-r["eager_local"]) for r in records),
        "worst_pilot_vs_eager_slope_error":max(s["absolute_error"] for s in slopes),
        "top1_agreement_count":sum(r["top1_equal"] for r in records),
        "slope_sign_agreement_count":sum(s["sign_matches"] for s in slopes),
        "slope_sign_n":len(slopes),
    }
    summary["passed"] = (summary["worst_full_vocab_logit_error"] < TOL_LOGIT
                         and summary["worst_pilot_vs_eager_gap_error"] < TOL_LOGIT
                         and summary["worst_pilot_vs_eager_local_error"] < TOL_LOCAL)
    return {"model_id":model_id, "hf_model_class":family, "data_files":files, "summary":summary,
            "torch":str(torch.__version__), "transformers":transformers.__version__,
            "numpy":np.__version__, "tokenizers":tokenizers.__version__, "python":platform.python_version(),
            "logit_tolerance":TOL_LOGIT, "local_tolerance":TOL_LOCAL, "records":cells, "slopes":slopes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", choices=["qwen", "smol"], required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = validate(args.cache, args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / (args.model+".json")).write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result["summary"], indent=2))
    if not result["summary"]["passed"]:
        raise SystemExit(1)
