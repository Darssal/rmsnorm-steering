# Open-weight middle-layer intervention

The pilot tests whether the sign and magnitude of a local RMSNorm probe response anticipate a change in a real decoder’s next-token logit margin. It includes two base language model families and two binary document tasks. Every successful run records eight measured doses for 128 previously unseen documents per model and task.

## Reproduce

Use Python 3.12, NumPy, tokenizers 0.21.4, PyTorch 2.7.1 CPU and transformers 4.53.3. The runtime here uses FP32 model arithmetic and four CPU threads. From this directory run the following commands.

```bash
python fetch.py --cache /path/to/cache > fetched.json
diff -u inputs.json fetched.json
OPENBLAS_NUM_THREADS=1 python run.py --cache /path/to/cache --model smol
OPENBLAS_NUM_THREADS=1 python run.py --cache /path/to/cache --model qwen
```

The fetch manifest pins upstream commits and SHA-256 hashes. It covers the base checkpoints HuggingFaceTB/SmolLM2-135M and Qwen/Qwen2.5-0.5B, SST binary train/test files and AG News train/test CSVs. For AG News we use headlines in the sports and business categories. Only content hashes, numerical summaries and code need distribution. The fetch script verifies transfer success. The manifest comparison verifies exact contents. For a fresh download after any mismatch, replace the mismatching cached file and repeat the comparison.

## Protocol

1. Use the existing source test partitions. Remove the same case- and whitespace-normalized text from the fitting pool if it appears in the test corpus. Sample 64 documents per class per role (probe, steering pool, held-out test), with no document reused. Use seed 42183 for the row allocation and save digests. This does not remove news articles about the same event or semantically near-duplicate reviews.
2. Prompt the base LM with the body truncated to 40 tokens before the fixed, task-specific suffix. Use identical text across models before tokenization. Take a sports-minus-business or positive-minus-negative *single next-token* margin. The readout need not agree with the corpus label and provides a performance diagnostic through clean test AUROC and accuracy. These margins are specific behavioral endpoints for the forced-choice prompts.
3. Take the input to block 15/30 (SmolLM2) or 12/24 (Qwen, zero-indexed) at the last prompt token. Fit a ridge label probe on the 128 independent probe rows after the block input RMSNorm. Use an intercept via feature/label centering, divide by the RMS centered row norm, and set the dual ridge coefficient to 0.1. Use normalized raw-residual class-mean differences from the steering pool. The primary intervention uses the first 16 examples per class. Angles for k=4/16/64 are descriptive. Orient both vectors using the positive class without using test activations or output behavior.
4. For each test example inject t times the original residual length times the unit intervention vector at the *block input*. This updates both the branch and the residual bypass. Reuse only preceding-token K/V states, which are independent of a last-token edit under causal masking. At each dose compare the actual post-norm scalar and real LM output margin. The zero-dose cache/full-sequence agreement and analytic-versus-actual discrepancies are checked numerically. The dose grid is 0, −0.001, 0.001, 0.05, 0.25, 0.75, 1.5 and 3. A central difference estimates the derivative of the terminal margin. An absolute derivative of 0.001 logit units per unit relative dose or less is treated as unresolved for sign analyses.
5. Compare the actual normalized probe readout with the epsilon-aware identity using c=unit(gamma * w), q=d*epsilon/||h||² and a fixed unit v. Local slope sign is compared to the central difference. The test checks the implementation. Prevalence of initial decline and discrimination of negative downstream slopes address separate empirical questions.

## Results and cached arrays

`results/<model>/<task>/summary.json` gives test-set summaries. `rows.csv` gives per-document, per-dose data including the normalized local score and downstream margin. Column `q` is the dimensionless epsilon. Column `phase` is defined by the signs of the epsilon-adjusted intercept and slope, for all nonnegative relative doses. Ordinary document sampling may yield empty phases.

`<cache>/measured/<model>/<task>/vectors.npz` stores raw FP32 block inputs (`h`), measured post-input-norm vectors (`z`), label-probe weights (`w`), effective pre-gain concept direction (`c`), normalized steering direction (`v`), comparison directions (`vs`, with k=4/16/64), `gamma`, source labels, role, content digest, unedited full-sequence output margin (`baseline_gap`), dose vector (`t`), held-out row indices (`test`) and held-out measured margin/probe matrices (`gap`, `local`). Rows in the matrices follow the order of `test`. For independent baselines, fit only on rows marked `probe` or `steer`, as specified by the baseline protocol.

The four cells are a fixed-layer, fixed-prompt, single-seed study of two small base models. The sample supports item-level variability conditional on the estimated directions. Assessment on new steering draws, layers, prompt formulations, larger checkpoints and free generation requires additional data.

## Direction-estimation sensitivity and endpoint derivatives

```bash
OPENBLAS_NUM_THREADS=1 python repeat.py --cache /path/to/cache --model smol
OPENBLAS_NUM_THREADS=1 python repeat.py --cache /path/to/cache --model qwen
OPENBLAS_NUM_THREADS=1 python decompose.py --cache /path/to/cache
OPENBLAS_NUM_THREADS=1 python uncertainty.py
```

Install SciPy for the last command. The sensitivity analysis computes the true gradient of the specified terminal margin with respect to the intervened token's block input, freezing model weights and previous-token prefix K/Vs. The derivative in relative-dose units for any unit direction v is ||h|| times grad(gap)·v. This gradient is available in each cache cell's `output_gradient.npy` and is validated against the held-out primary central difference. The repeat script estimates 20 directions each at k=4 and k=16, sampling without replacement from fixed disjoint 64-per-class direction-fit pools. At k=64 there is only one distinct direction. New draws share the same fitting pool and test items. Report their spread descriptively. Endpoint gradient results describe infinitesimal dose; empirical finite-dose curves are available for the primary direction.

`decomposition.json` resolves the terminal gradient into radial and tangential contributions to the infinitesimal movement along v. This yields the first-order effect of prescribing fixed residual norm at the site. It does not isolate the causal contribution of any single downstream module. The cosine score compares the measured terminal gradient to the analytic local probe gradient at the same input.

`uncertainty.json` reports two-sided 95% Wilson intervals for event prevalence and percentile intervals from 2,000 document resamples stratified by true corpus class for fixed-direction rank statistics. Each model uses the same source documents within a task. Cross-model pooling would count documents twice. Sparse minority counts can yield unstable AUROCs; the tabulated intervals are descriptive.

Run `python rare.py --cache /path/to/cache` to replay every acute-angle initial local decline in the repeated-direction screen. Run `python figure.py` to render the four-panel primary result with Matplotlib. See FINDINGS.md for effect sizes and intervals.
