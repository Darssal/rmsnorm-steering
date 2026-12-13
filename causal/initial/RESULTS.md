# Initial terminal slopes

The first sign is native and the second frozen. Absolute slopes up to 0.001 are unresolved. Intervals use exact binomial bounds for switch rates and 10,000 label-stratified resamples for the mean difference.

| Model | Task | −− | −+ | +− | ++ | Unresolved | Switches / native negatives [95% CI] | Mean difference [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Qwen2.5-0.5B | AG News | 39 | 0 | 1 | 88 | 0 | 0/39 [0.0%, 9.0%] | +0.02226 [+0.01683, +0.02781] |
| Qwen2.5-0.5B | SST-2 | 3 | 0 | 0 | 125 | 0 | 0/3 [0.0%, 70.8%] | -0.00122 [-0.00372, +0.00129] |
| SmolLM2-135M | AG News | 96 | 0 | 0 | 32 | 0 | 0/96 [0.0%, 3.8%] | -0.00254 [-0.00704, +0.00198] |
| SmolLM2-135M | SST-2 | 88 | 0 | 3 | 37 | 0 | 0/88 [0.0%, 4.1%] | +0.09107 [+0.08334, +0.09886] |

## Derivative checks

| Model | Task | Frozen checks | Max error | Sign mismatches | Native checks | Median error | Max error | Sign mismatches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | AG News | 16 | 7.1e-06 | 0 | 128 | 0.00069 | 0.0037 | 0 |
| Qwen2.5-0.5B | SST-2 | 16 | 1.5e-05 | 0 | 128 | 0.00098 | 0.0047 | 0 |
| SmolLM2-135M | AG News | 16 | 3.6e-06 | 0 | 128 | 0.0007 | 0.0028 | 0 |
| SmolLM2-135M | SST-2 | 16 | 2.6e-06 | 0 | 128 | 0.00055 | 0.0017 | 0 |
