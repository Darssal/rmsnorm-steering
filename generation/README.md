# Reproduce paired open-ended generation

Use the pinned libraries from models/README.md and the Qwen2.5-1.5B-Instruct blobs from external/model_manifest.json. Gather the source TSVs with models/fetch.py and the checkpoint with external/fetch.py. Run both commands below from this directory, replacing the cache path.

```bash
OPENBLAS_NUM_THREADS=1 python corpus.py --cache /path/to/cache --out splits.check.csv
diff -u splits.csv splits.check.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python generate.py --cache /path/to/cache
```

The frozen protocol and document selection manifest establish the intervention specification and cohort. Per-batch checkpoints under the cache's generation-review directory permit resumption with the same protocol, pinned model, dtype, cohort and batch size. Use an empty generation-review cache for an independent rerun. The fit.npz archive stores the linear probe, gain-adjusted direction, raw-residual CAA direction, gain and probe mean used in the study.

Each outputs.jsonl record describes one document in one arm. Its prompt identifier is a content hash of the underlying SST test document. The continuation string is decoded exclusively from generated IDs, omitting stop and tokenizer special tokens. The model can independently echo the opening. The evaluator is given only blinded continuations for scoring.

* `evaluated_steps` includes the readout that emitted a stopping token on EOS-terminated trajectories. `n_tokens` excludes that stopping token.
* `steps[].local_pre` is the measured linear probe on the own-trajectory pre-edit residual with its native denominator. `local_post` is the measured probe after the arm-specific operator. `analytic_post` uses the same arm-specific unrounded formula. BF16 edits, normalization and learned gain round before the scalar projection.
* `steps[].slope` is the analytic initial native-RMSNorm derivative on that step's own pre-edit residual. `local_negative_steps` counts such negative derivatives. For clean and frozen arms this native derivative is a hypothetical diagnostic. The frozen operator's own unrounded relative-dose derivative is b/sqrt(1+q). `actual_finite_negative_steps` counts observed decreases at the assigned edit, relative to the pre-edit probe on the same trajectory. On the clean arm this finite difference is zero.
* `steps[].a,u,q` give concept cosine, steering cosine and relative epsilon. `steps[].selected_id` includes a stop ID where applicable.
* `first_probe_score` is the clean first-step centered label-probe score before the first assigned edit. Its held-out corpus-label AUROC assesses source sentiment information in eight-field openings. It does not assess the sentiment of generated continuations.

The three runs for the same cue can branch immediately in greedy decoding. A difference in text or length is an endpoint of this complete intervention policy. It does not isolate a particular post-divergence token transition. The independent scoring protocol and paired comparisons use the prompt as the unit of analysis.

After generation, run `python audit.py` to check every stored local derivative, trajectory length, token sequence, common initial state across arms, and the difference between the analytic unrounded and measured reduced-precision local score. A cross-check of all selected source digests in the SST/AG News main, external replication and outcome calibration splits found zero document or normalized eight-field opening matches to the new 128 test openings. The protocol's deduplication concerns exact source text and openings. Semantic near-duplicates could remain.
