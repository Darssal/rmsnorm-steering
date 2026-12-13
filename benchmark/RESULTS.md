# Cross-domain validation on IMDb

The Amazon probe and Yelp direction use separate review domains. The primary direction uses 16 examples per class and seed 7.

Maximum absolute local numerical error across nine directions = 2.09e-05.

| Readout | Accuracy | AUROC | 95% interval |
|---|---:|---:|---:|
| Probe | 0.738 | 0.823 | 0.771–0.871 |
| Logit gap | 0.672 | 0.826 | 0.774–0.873 |

For angle 75.9 degrees, local declines occurred on 0/256 prompts and terminal declines on 11/256. The Spearman correlation was -0.034. The sign at dose 0.02 agreed with the initial sign on 254/256 prompts.

Local-slope AUROC for terminal increases = 0.551 (95% interval 0.315–0.794). The paired difference interval relative to the negative initial score is [-0.5492074174411028, 0.25828735965931077].

| Relative dose | Terminal declines | Median change |
|---:|---:|---:|
| 0.001 | 11/256 | 0.0016 |
| 0.02 | 9/256 | 0.0333 |
| 0.2 | 9/256 | 0.3762 |
| 1 | 5/256 | 1.7264 |
| 4 | 36/256 | 1.0736 |

## Sensitivity on the same 256 test reviews

| k | Seed | Angle | Local declines | Terminal declines | AUROC | Always-positive accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 7 | 79.7° | 0 | 62 | 0.502 | 0.758 |
| 4 | 23 | 76.7° | 0 | 0 | undefined | 1.000 |
| 4 | 61 | 88.9° | 0 | 10 | 0.485 | 0.961 |
| 16 | 7 | 75.9° | 0 | 11 | 0.551 | 0.957 |
| 16 | 23 | 71.1° | 0 | 52 | 0.584 | 0.797 |
| 16 | 61 | 81.0° | 0 | 0 | undefined | 1.000 |
| 64 | 7 | 71.9° | 0 | 5 | 0.629 | 0.980 |
| 64 | 23 | 70.0° | 0 | 1 | 0.702 | 0.996 |
| 64 | 61 | 74.6° | 0 | 0 | undefined | 1.000 |
