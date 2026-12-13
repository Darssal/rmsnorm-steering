# External replication results

Qwen2.5-1.5B-Instruct, FP32, last-token intervention at zero-based block 14 of 28. The local probe and CAA vector were fit on separate canonical-order examples and held fixed across both presentations of every test document.

| Task | Option order | Test n | Probe AUC | Clean margin AUC | Clean accuracy | Predicted local negatives | Negative terminal slopes / resolved | Terminal negative AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SST-2 sentiment | positive / negative | 64 | 0.934 | 0.976 | 0.906 | 0 | 20 / 64 | 0.961 |
| SST-2 sentiment | negative / positive | 64 | 0.929 | 0.970 | 0.891 | 0 | 25 / 64 | 0.968 |
| AG News headline | sports / business | 64 | 0.889 | 0.978 | 0.766 | 0 | 26 / 64 | 0.527 |
| AG News headline | business / sports | 64 | 0.877 | 0.941 | 0.844 | 0 | 39 / 64 | 0.599 |

| Task | Terminal sign changes / resolved pairs | Paired flip rate [95% CI] | Clean choice changes / pairs | Swapped − canonical clean AUROC [95% CI] |
|---|---:|---:|---:|---:|
| SST-2 sentiment | 5 / 64 | 0.078 [0.016, 0.141] | 3 / 64 | -0.006 [-0.022, 0.005] |
| AG News headline | 15 / 64 | 0.234 [0.141, 0.344] | 11 / 64 | -0.036 [-0.078, -0.006] |

## Exploratory rank controls

A low predicted local slope, a low clean logit margin and a low probe score were compared as rankings for a negative terminal slope. These control orientations were selected after examining the first sentiment arm. Intervals are paired document bootstrap estimates, without multiplicity correction.

| Task | Option order | Geometry AUC | Negative clean margin AUC | Negative probe score AUC | Geometry − clean AUC [95% CI] |
|---|---|---:|---:|---:|---:|
| SST-2 sentiment | positive / negative | 0.961 | 0.993 | 0.958 | -0.032 [-0.073, -0.003] |
| SST-2 sentiment | negative / positive | 0.968 | 0.987 | 0.966 | -0.018 [-0.056, 0.010] |
| AG News headline | sports / business | 0.527 | 0.049 | 0.198 | 0.479 [0.317, 0.637] |
| AG News headline | business / sports | 0.599 | 0.116 | 0.262 | 0.483 [0.299, 0.656] |

The sign of the clean-margin ranking can reverse between tasks. Reversing a score replaces AUROC by one minus the tabulated value. Choosing the sign on the test labels would give an optimistic performance estimate. The within-label counts and AUROCs are released separately.

For SST-2 sentiment, 5 of 61 resolved pairs with an identical clean label changed the terminal slope sign. Requiring |slope| > 0.1 in both arms left 5 flips among 64 resolved pairs.
For AG News headline, 13 of 53 resolved pairs with an identical clean label changed the terminal slope sign. Requiring |slope| > 0.1 in both arms left 15 flips among 64 resolved pairs.

Across the four arms the largest local analytic-to-measured scalar error was 1.14e-07. The largest zero-dose cached/full logit-gap discrepancy was 3.58e-05. Every test cohort had 32 items per class. The two orders use the same 64 documents per task. Bootstrap intervals resample paired documents within each corpus class. Per-document outcomes and paired diagnostics are in results/.

These endpoints reflect a forced choice at the first generated-token position. Sensitivity to label order can change a document-level intervention response even when the same label is preferred under both presentations. Generalization to new datasets, free generation and other checkpoints requires separate measurement.
