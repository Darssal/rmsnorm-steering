# Does local geometry add predictive value beyond the clean logit margin?

The raw geometry rule needs no terminal intervention labels. The supervised comparison uses 64 additional canonical-order interventions per task, balanced across true corpus classes, to learn associations with endpoint sign. Each new calibration document receives both signed doses. The underlying probe, CAA direction, target word pair and previous external test cohorts stay fixed. Original test outcomes had already been inspected when this follow-up was specified. The calibration coefficients were learned on new documents and frozen across both test orders.

| Task | Calibration negative / resolved | Clean-only coefficient | Combined clean / geometry coefficients |
|---|---:|---:|---:|
| SST-2 | 20 / 64 | -1.595 | -1.020 / -1.162 |
| AG News | 26 / 64 | 1.701 | 1.675 / -0.115 |

Positive coefficients mean larger standardized feature values increase predicted terminal-negative probability. The intercepts and training normalization constants are in the evaluation JSON. Each task estimates its own coefficients.

| Task | Test order | Negative / resolved | Raw geometry AUC | Fitted geometry AUC | Fitted clean AUC | Combined AUC | Paired Δ AUC [95% CI] | Paired Δ log loss [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | canonical | 20 / 64 | 0.961 | 0.961 | 0.993 | 0.983 | -0.010 [-0.034, 0.004] | -0.050 [-0.088, -0.013] |
| SST-2 | swapped | 25 / 64 | 0.968 | 0.968 | 0.987 | 0.988 | 0.001 [-0.018, 0.022] | -0.060 [-0.094, -0.026] |
| AG News | canonical | 26 / 64 | 0.527 | 0.527 | 0.951 | 0.942 | -0.009 [-0.025, 0.001] | 0.012 [0.004, 0.021] |
| AG News | swapped | 39 / 64 | 0.599 | 0.599 | 0.884 | 0.880 | -0.004 [-0.016, 0.005] | 0.004 [-0.004, 0.013] |

Δ denotes combined minus clean-only. Positive AUROC and negative log-loss differences favor adding geometry. Intervals are paired across 2,000 stratified document resamples conditional on the calibration fit. The true corpus class is used to report the stratified readout and does not enter either forecast. Where every response in a class has the same sign, within-class AUROC is undefined. Full log losses, denominator counts and all per-document prediction probabilities are released.

## Within true corpus class

| Task | Order | True class | Negative / resolved | Fitted clean AUC | Combined AUC |
|---|---|---|---:|---:|---:|
| SST-2 | canonical | negative | 20 / 32 | 0.979 | 0.938 |
| SST-2 | canonical | positive | 0 / 32 | undefined | undefined |
| SST-2 | swapped | negative | 25 / 32 | 0.960 | 0.954 |
| SST-2 | swapped | positive | 0 / 32 | undefined | undefined |
| AG News | canonical | business | 3 / 32 | 1.000 | 1.000 |
| AG News | canonical | sports | 23 / 32 | 0.826 | 0.802 |
| AG News | swapped | business | 10 / 32 | 0.623 | 0.600 |
| AG News | swapped | sports | 29 / 32 | 0.920 | 0.931 |

## Exploratory duplicate-feature control

This sensitivity check was added after viewing the sentiment log losses. A model using two identical standardized clean margins has the same parameter count as the combined model. With an L2 penalty it retains the same ranking and halves the effective penalty on the net clean coefficient. This isolates how much of the log-loss change might reflect regularization rather than new information.

| Task | Order | Duplicate-clean log loss | Combined log loss | Combined − duplicate [95% CI] |
|---|---|---:|---:|---:|
| SST-2 | canonical | 0.266 | 0.251 | -0.015 [-0.052, 0.020] |
| SST-2 | swapped | 0.342 | 0.309 | -0.033 [-0.067, -0.00026] |
| AG News | canonical | 0.293 | 0.328 | 0.035 [0.017, 0.049] |
| AG News | swapped | 0.476 | 0.454 | -0.022 [-0.061, 0.010] |
