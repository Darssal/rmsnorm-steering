"""Single-backward decomposition of an endpoint derivative under denominator freezing."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "models"))
from run import TASKS, padded, packs, select


def sign_table(native, frozen, threshold):
    nres = np.abs(native) > threshold
    fres = np.abs(frozen) > threshold
    both = nres & fres
    nneg, fneg = native < 0, frozen < 0
    cells = [[int(np.sum(both & (nneg == a) & (fneg == b))) for b in (True, False)]
             for a in (True, False)]
    native_minus_denom = sum(cells[0])
    if native_minus_denom:
        ci = binomtest(cells[0][1], native_minus_denom).proportion_ci(.95, method="exact")
        conditional = [cells[0][1] / native_minus_denom, ci.low, ci.high]
    else:
        conditional = None
    return dict(threshold=threshold, matrix_rows_native_neg_pos_cols_frozen_neg_pos=cells,
                native_unresolved=int(sum(~nres)), frozen_unresolved=int(sum(~fres)),
                either_unresolved=int(sum(~both)), jointly_resolved=int(sum(both)),
                flipped=int(cells[0][1] + cells[1][0]),
                native_negative_switch_to_positive_rate_and_exact_ci95=conditional)


def summary(records):
    def column(key):
        return np.array([r[key] for r in records])
    native = column("native_derivative")
    frozen = column("frozen_derivative")
    diff = native - frozen
    fd = column("native_primary_finite_difference")
    check = np.array([r["frozen_explicit_autograd"] is not None for r in records])
    direct = np.array([r['frozen_explicit_autograd'] for r in records if r['frozen_explicit_autograd'] is not None])
    sorted_error = abs(frozen[check] - direct)
    label = column("label")
    rng = np.random.default_rng(2401)
    draws = np.column_stack([rng.choice(np.flatnonzero(label == s), size=(10000, int(sum(label == s))))
                             for s in (0, 1)])
    return dict(n=len(records), sign_tables=[sign_table(native, frozen, t) for t in (.001, 0., .01)],
                native_minus_frozen_mean=float(diff.mean()),
                paired_mean_stratified_bootstrap_ci95=np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist(),
                native_minus_frozen_median=float(np.median(diff)),
                median_absolute_difference=float(np.median(abs(diff))),
                num_positive_native_minus_frozen=int(np.sum(diff > 0)),
                native_vs_existing_finite_difference_max_error=float(max(abs(native - fd))),
                native_vs_existing_finite_difference_median_error=float(np.median(abs(native - fd))),
                native_vs_existing_finite_difference_sign_disagreements=int(sum((native < 0) != (fd < 0))),
                frozen_explicit_autograd_check_n=int(sum(check)), frozen_explicit_max_error=float(max(sorted_error)),
                frozen_explicit_median_error=float(np.median(sorted_error)),
                frozen_explicit_sign_disagreements=int(sum((frozen[check] < 0) != (direct < 0))))


def measure(args, model, tokenizer, task):
    source = args.cache / "measured" / args.model / task / "vectors.npz"
    with np.load(source, allow_pickle=False) as z:
        all_rows = select(args.cache, task)
        assert np.array_equal(z["id"], [r[1] for r in all_rows])
        test = z["test"]
        rows = [all_rows[i] for i in test]
        v = torch.from_numpy(z["v"].astype(np.float32))
        eps, layer = float(z["norm_epsilon"]), int(z["layer"])
        dose = z["t"]
        plus, minus = [int(np.flatnonzero(dose == t)[0]) for t in (.001, -.001)]
        primary_fd = (z["gap"][:, plus] - z["gap"][:, minus]) / .002
    labels = np.array([r[3] for r in rows])
    audit_ids = set(np.concatenate([np.flatnonzero(labels == y)[:8] for y in (0, 1)]))
    pre, suffix, pos_word, neg_word = TASKS[task]
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    pos, neg = encode(pos_word), encode(neg_word)
    assert len(pos) == len(neg) == 1
    ids = [encode(pre + r[2])[:40] + encode(suffix) for r in rows]
    lm = model.get_output_embeddings().weight
    readout = lm[pos[0]] - lm[neg[0]]
    block = model.model.layers[layer]
    norm = block.input_layernorm
    records = []
    for batch in packs(sorted(range(len(rows)), key=lambda i: len(ids[i])), args.batch):
        audit = [i for i in batch if i in audit_ids]
        cases = batch + audit
        n = len(batch)
        tok, mask, pids = padded([ids[i] for i in cases])
        with torch.no_grad():
            cache = model.model(input_ids=tok[:, :-1], attention_mask=mask[:, :-1],
                                position_ids=pids[:, :-1], use_cache=True).past_key_values
        t = torch.zeros(len(cases), requires_grad=True)
        state = {}
        def add(_, inputs):
            clean_h = inputs[0].detach()
            state["h"] = clean_h
            return (clean_h + t[:, None, None] * clean_h.norm(dim=-1, keepdim=True) * v,
                    *inputs[1:])
        def save_and_freeze(module, inputs, native_z):
            state["z"] = native_z
            if audit:
                # A second arm in this batch implements the frozen denominator literally.
                clean_rms = (state["h"][n:].float().square().mean(-1, keepdim=True) + eps).sqrt()
                frozen_z = inputs[0][n:] / clean_rms * module.weight
                return torch.cat([native_z[:n], frozen_z], dim=0)
            return native_z
        replace = block.register_forward_pre_hook(add)
        watch = norm.register_forward_hook(save_and_freeze)
        try:
            last = model.model(input_ids=tok[:, -1:], attention_mask=mask,
                               position_ids=pids[:, -1:], past_key_values=cache, use_cache=True).last_hidden_state
            gap = last[:, -1] @ readout
            grad_t, grad_z = torch.autograd.grad(gap.sum(), (t, state["z"]))
        finally:
            replace.remove()
            watch.remove()
        h = state["h"][:n, 0].double()
        z_clean = state["z"].detach()[:n, 0].double()
        radius = h.norm(dim=-1)
        u = (h @ v.double()) / radius
        q = h.shape[1] * eps / radius.square()
        gz_dot_z = (grad_z[:n, 0].double() * z_clean).sum(dim=-1)
        denom_contrib = -u * gz_dot_z / (1 + q)
        natural = grad_t[:n].double()
        frozen = natural - denom_contrib
        direct_lookup = {i: float(grad_t[n + j]) for j, i in enumerate(audit)}
        for j, i in enumerate(batch):
            records.append(dict(model=args.model, task=task, index=i, sample_sha256=rows[i][1], label=rows[i][3],
                                u=float(u[j]), q=float(q[j]), downstream_grad_dot_clean_z=float(gz_dot_z[j]),
                                native_derivative=float(natural[j]), frozen_derivative=float(frozen[j]),
                                native_minus_frozen=float(denom_contrib[j]), native_primary_finite_difference=float(primary_fd[i]),
                                frozen_explicit_autograd=direct_lookup.get(i)))
    records.sort(key=lambda r: r["index"])
    assert [r["index"] for r in records] == list(range(128))
    result = summary(records)
    assert result["frozen_explicit_max_error"] < 5e-4
    assert result["frozen_explicit_sign_disagreements"] == 0
    result.update(model=args.model, task=task, layer_zero_index=layer, norm_epsilon=eps,
                  threshold_note="rows/columns ordered negative then positive")
    outdir = args.output / args.model / task
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    (outdir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--model", required=True, choices=["smol", "qwen"])
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--task", action="append", choices=list(TASKS))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2, choices=(1, 2))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    wd = args.cache / args.model
    tokenizer = Tokenizer.from_file(str(wd / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(wd, torch_dtype=torch.float32,
                                                attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    for task in args.task or TASKS:
        measure(args, model, tokenizer, task)


if __name__ == "__main__":
    main()
