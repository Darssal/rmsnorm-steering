"""Explore the paired terminal effect of freezing one RMSNorm denominator."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from run import TASKS, packs, padded, select

DOSES = (0., .05, .25, .75)
RESOLUTION = 1e-4


def summarize(records, model_name, task):
    out = []
    for t in DOSES:
        rows = [r for r in records if r["dose"] == t]
        labels = np.array([r["label"] for r in rows])
        natural = np.array([r["natural_gap"] - r["clean_gap"] for r in rows])
        frozen = np.array([r["frozen_gap"] - r["clean_gap"] for r in rows])
        paired = natural - frozen
        rng = np.random.default_rng(24896)
        strata = [np.flatnonzero(labels == label) for label in (0, 1)]
        samples = np.column_stack([rng.choice(group, size=(10000, len(group))) for group in strata])
        lower, upper = np.quantile(paired[samples].mean(axis=1), [.025, .975])
        resolved = (np.abs(natural) > RESOLUTION) & (np.abs(frozen) > RESOLUTION)
        flips = (natural < 0) != (frozen < 0)
        scales = np.array([r["denom_ratio"] for r in rows])
        out.append(dict(model=model_name, task=task, dose=t, n=len(rows),
                        mean_natural_shift=float(natural.mean()), mean_frozen_shift=float(frozen.mean()),
                        mean_natural_minus_frozen=float(paired.mean()), ci95_low=float(lower),
                        ci95_high=float(upper), median_absolute_difference=float(np.median(abs(paired))),
                        signs_resolved=int(sum(resolved)), opposite_signs=int(sum(flips & resolved)),
                        negative_natural=int(sum((natural < -RESOLUTION) & resolved)),
                        negative_frozen=int(sum((frozen < -RESOLUTION) & resolved)),
                        denominator_ratio_range=[float(scales.min()), float(scales.max())]))
    return out


@torch.inference_mode()
def measure(args, model, tokenizer, task):
    if args.vectors:
        source = args.vectors / args.model / task / "vectors.npz"
    else:
        source = args.cache / "measured" / args.model / task / "vectors.npz"
    rows = select(args.cache, task)
    with np.load(source, allow_pickle=False) as z:
        assert np.array_equal(z["id"], np.array([r[1] for r in rows]))
        test_ids, all_doses, natural_reference = z["test"], z["t"], z["gap"]
        layer, epsilon = int(z["layer"]), float(z["norm_epsilon"])
        direction = torch.from_numpy(z["v"].astype(np.float32))
    lookup = {idx: pos for pos, idx in enumerate(test_ids)}
    keep = []
    for label in (0, 1):
        keep.extend(i for i in [j for j in test_ids if rows[j][3] == label][:16])
    assert len(keep) == 32
    pre, suf, pos_word, neg_word = TASKS[task]
    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids
    pos, neg = encode(pos_word), encode(neg_word)
    assert len(pos) == len(neg) == 1
    lm = model.get_output_embeddings().weight
    gap_direction = lm[pos[0]] - lm[neg[0]]
    ids = {i: encode(pre + rows[i][2])[:40] + encode(suf) for i in keep}
    order = sorted(keep, key=lambda i: len(ids[i]))
    block = model.model.layers[layer]
    norm = block.input_layernorm
    results = []
    max_baseline_tol = max_natural_difference = max_freeze_difference = 0.
    for batch in packs(order, args.batch):
        n = len(batch)
        tok, mask, pids = padded([ids[i] for i in batch + batch])
        cache = model.model(input_ids=tok[:, :-1], attention_mask=mask[:, :-1],
                            position_ids=pids[:, :-1], use_cache=True).past_key_values
        def denominator(x):
            return (x.float().square().mean(-1, keepdim=True) + epsilon).sqrt()
        for t in DOSES:
            state = {}
            def add(module, inputs):
                x = inputs[0]
                state["clean_denom"] = denominator(x)
                shift = t * x.norm(dim=-1, keepdim=True) * direction
                return (x + shift, *inputs[1:])
            def freeze(module, inputs, out):
                x = inputs[0]
                ratio = denominator(x) / state["clean_denom"]
                state["scale"] = ratio[:n, -1, 0].cpu().numpy()
                frozen_out = out[n:] * ratio[n:]
                reconstructed = x[n:] / state["clean_denom"][n:] * norm.weight
                state["error"] = float((frozen_out - reconstructed).abs().max())
                return torch.cat([out[:n], frozen_out], dim=0)
            edit = block.register_forward_pre_hook(add)
            edit_norm = norm.register_forward_hook(freeze)
            try:
                output = model.model(input_ids=tok[:, -1:], attention_mask=mask, position_ids=pids[:, -1:],
                                     past_key_values=cache, use_cache=True)
            finally:
                edit.remove()
                edit_norm.remove()
            cache.crop(tok.shape[1] - 1)
            gap = (output.last_hidden_state[:, -1] @ gap_direction).numpy()
            gnat, gfroz = gap[:n], gap[n:]
            max_freeze_difference = max(max_freeze_difference, state["error"])
            if t == 0:
                clean = gnat.copy()
                max_baseline_tol = max(max_baseline_tol, float(np.max(abs(gnat - gfroz))))
            j = int(np.flatnonzero(all_doses == t)[0])
            for k, i in enumerate(batch):
                expected = natural_reference[lookup[i], j]
                max_natural_difference = max(max_natural_difference, float(abs(expected - gnat[k])))
                results.append(dict(model=args.model, task=task, sample_sha256=rows[i][1],
                                    label=rows[i][3], dose=t, clean_gap=float(clean[k]),
                                    natural_gap=float(gnat[k]), frozen_gap=float(gfroz[k]),
                                    denom_ratio=float(state["scale"][k])))
    assert max_baseline_tol < 1e-5, max_baseline_tol
    assert max_natural_difference < .005, max_natural_difference
    assert max_freeze_difference < 5e-5, max_freeze_difference
    output_dir = args.output / args.model / task
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "rows.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    desc = dict(layer_zero_index=layer, epsilon=epsilon,
                max_zero_dose_gap_discrepancy=max_baseline_tol,
                max_natural_vs_main_run_discrepancy=max_natural_difference,
                max_frozen_layer_vs_direct_formula_error=max_freeze_difference,
                rows=summarize(results, args.model, task))
    (output_dir / "summary.json").write_text(json.dumps(desc, indent=2) + "\n")
    print(args.model, task, json.dumps(desc), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["smol", "qwen"], required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--vectors", type=Path, help="alternate measured-vectors root")
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--task", action="append", choices=list(TASKS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    wd = args.cache / args.model
    tokenizer = Tokenizer.from_file(str(wd / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(wd, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    for task in args.task or TASKS:
        measure(args, model, tokenizer, task)


if __name__ == "__main__":
    main()
