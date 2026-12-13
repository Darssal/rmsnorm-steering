"""Render initial-causal derivative results from all four checked summaries."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
data = [json.loads(p.read_text()) for p in sorted(root.glob("results/*/*/summary.json"))]
rows = ["# Initial terminal slopes", "",
        "The first sign is native and the second frozen. Absolute slopes up to 0.001 are unresolved. Intervals use exact binomial bounds for switch rates and 10,000 label-stratified resamples for the mean difference.", "",
        "| Model | Task | −− | −+ | +− | ++ | Unresolved | Switches / native negatives [95% CI] | Mean difference [95% CI] |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
names = {"smol": "SmolLM2-135M", "qwen": "Qwen2.5-0.5B", "sst": "SST-2", "news": "AG News"}
for d in data:
    s = d["sign_tables"][0]
    (nn, np), (pn, pp) = s["matrix_rows_native_neg_pos_cols_frozen_neg_pos"]
    low, high = d["paired_mean_stratified_bootstrap_ci95"]
    cond = s["native_negative_switch_to_positive_rate_and_exact_ci95"]
    bounds = f"{100 * cond[1]:.1f}%, {100 * cond[2]:.1f}%" if cond is not None else "undefined"
    rows.append(f"| {names[d['model']]} | {names[d['task']]} | {nn} | {np} | {pn} | {pp} | "
                f"{s['either_unresolved']} | {np}/{nn+np} [{bounds}] | {d['native_minus_frozen_mean']:+.5f} [{low:+.5f}, {high:+.5f}] |")
rows += ["", "## Derivative checks", "",
         "| Model | Task | Frozen checks | Max error | Sign mismatches | Native checks | Median error | Max error | Sign mismatches |",
         "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
for d in data:
    rows.append(f"| {names[d['model']]} | {names[d['task']]} | {d['frozen_explicit_autograd_check_n']} | "
                f"{d['frozen_explicit_max_error']:.2g} | {d['frozen_explicit_sign_disagreements']} | "
                f"{d['n']} | {d['native_vs_existing_finite_difference_median_error']:.2g} | "
                f"{d['native_vs_existing_finite_difference_max_error']:.2g} | {d['native_vs_existing_finite_difference_sign_disagreements']} |")
(root / "RESULTS.md").write_text("\n".join(rows)+"\n", encoding="utf8", newline="\n")
