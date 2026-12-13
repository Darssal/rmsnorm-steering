"""Render the paired-effect table from measured logit gaps."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
models = {"smol": "SmolLM2-135M", "qwen": "Qwen2.5-0.5B"}
tasks = {"sst": "SST-2", "news": "AG News"}
lines = ["# Paired logit changes under denominator freezing", "",
         "The difference is native minus frozen. Intervals use 10,000 paired resamples stratified by label. Each cell reuses 32 prompts across doses. A sign pair requires both absolute changes to exceed 0.0001.", "",
         "| Model | Task | Dose | Native | Frozen | Difference [95% CI] | Median absolute difference | Opposite signs / resolved |",
         "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |"]
checks = []
for name, model in models.items():
    for task, task_label in tasks.items():
        p = ROOT / "results" / name / task / "summary.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        checks.append(data)
        for x in data["rows"]:
            if x["dose"] == 0:
                continue
            lines.append(f"| {model} | {task_label} | {x['dose']:.2f} | "
                         f"{x['mean_natural_shift']:+.5f} | {x['mean_frozen_shift']:+.5f} | "
                         f"{x['mean_natural_minus_frozen']:+.6f} [{x['ci95_low']:+.6f}, {x['ci95_high']:+.6f}] | "
                         f"{x['median_absolute_difference']:.5f} | {x['opposite_signs']}/{x['signs_resolved']} |")
lines += ["", "## Maximum absolute discrepancies", ""]
for key in ("max_zero_dose_gap_discrepancy", "max_natural_vs_main_run_discrepancy", "max_frozen_layer_vs_direct_formula_error"):
    lines.append(f"- {key} = {max(x[key] for x in checks):.3g}")
(ROOT / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf8", newline="\n")
