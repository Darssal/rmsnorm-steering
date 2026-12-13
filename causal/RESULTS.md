# Paired logit changes under denominator freezing

The difference is native minus frozen. Intervals use 10,000 paired resamples stratified by label. Each cell reuses 32 prompts across doses. A sign pair requires both absolute changes to exceed 0.0001.

| Model | Task | Dose | Native | Frozen | Difference [95% CI] | Median absolute difference | Opposite signs / resolved |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| SmolLM2-135M | SST-2 | 0.05 | -0.01642 | -0.02025 | +0.003836 [+0.003207, +0.004518] | 0.00336 | 0/32 |
| SmolLM2-135M | SST-2 | 0.25 | -0.20458 | -0.20470 | +0.000119 [-0.001005, +0.001138] | 0.00128 | 0/32 |
| SmolLM2-135M | SST-2 | 0.75 | -0.35057 | -0.42930 | +0.078736 [+0.060154, +0.099477] | 0.07246 | 1/32 |
| SmolLM2-135M | AG News | 0.05 | -0.02449 | -0.02443 | -0.000059 [-0.000413, +0.000294] | 0.00069 | 0/32 |
| SmolLM2-135M | AG News | 0.25 | -0.13180 | -0.13332 | +0.001521 [-0.000004, +0.003217] | 0.00153 | 0/32 |
| SmolLM2-135M | AG News | 0.75 | -0.51973 | -0.66270 | +0.142968 [+0.088495, +0.202807] | 0.14699 | 0/32 |
| Qwen2.5-0.5B | SST-2 | 0.05 | +0.09029 | +0.08972 | +0.000568 [+0.000125, +0.001002] | 0.00089 | 0/32 |
| Qwen2.5-0.5B | SST-2 | 0.25 | +0.37322 | +0.33890 | +0.034324 [+0.027577, +0.041211] | 0.03616 | 1/32 |
| Qwen2.5-0.5B | SST-2 | 0.75 | +1.00008 | +0.72352 | +0.276565 [+0.189132, +0.362036] | 0.32744 | 1/32 |
| Qwen2.5-0.5B | AG News | 0.05 | +0.02913 | +0.02862 | +0.000511 [+0.000066, +0.000991] | 0.00131 | 0/32 |
| Qwen2.5-0.5B | AG News | 0.25 | -0.03156 | -0.01783 | -0.013733 [-0.021650, -0.004319] | 0.01949 | 0/32 |
| Qwen2.5-0.5B | AG News | 0.75 | -0.70460 | -0.45825 | -0.246346 [-0.388665, -0.102020] | 0.48680 | 4/32 |

## Maximum absolute discrepancies

- max_zero_dose_gap_discrepancy = 0
- max_natural_vs_main_run_discrepancy = 1.05e-05
- max_frozen_layer_vs_direct_formula_error = 3.81e-06
