# Measured token trajectories in open-ended review continuation

Qwen2.5-1.5B-Instruct generated 384 continuations for 128 held-out SST openings. The fitting and generation conditions follow PROTOCOL.md. The source-label probe trained on the continuation template achieved held-out AUROC 0.781 on the first pre-edit state. The steering direction made an angle of 76.38° with its gain-adjusted coefficient.

| Arm | Prompts | Evaluated prediction steps | Local initial native-RMSNorm declines on these states | Observed local decreases at assigned dose | Mean new token count | Capped at 32 tokens |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 128 | 2,993 | 0 | 0 | 22.55 | 22 |
| Native, t=0.25 | 128 | 2,962 | 0 | 0 | 22.26 | 15 |
| Frozen, t=0.25 | 128 | 2,952 | 0 | 0 | 22.18 | 15 |

All 384 continuations contained visible text. On the native treatment's own trajectory, zero of 128 prompts encountered an initially negative local derivative. The two-sided 95% Wilson upper limit is 2.91% at the prompt level, conditional on this steering direction and decoding policy. Steps are repeated measurements within each generated document. The counts include the prediction step that emits an end token. The extra probe diagnostic on clean and frozen states evaluates the hypothetical native derivative there, and the assigned clean dose is zero.

All 8,907 derivative values recomputed from the stored cosine coordinates and epsilon terms agree with their archived values. Initial pre-edit coordinates and probe scores matched exactly across arms. The maximum difference between the finite-dose analytic expression and the observed BF16 local score was 0.0001742 in the native arm and 0.0002026 in the frozen arm. The generated texts and token IDs remain available for the independently specified, blinded sentiment endpoint in generation_eval.
