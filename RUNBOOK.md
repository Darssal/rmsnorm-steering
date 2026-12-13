# Rebuild the RMSNorm study

Use a fresh working copy of the repository, retaining the directory layout. The commands below start in its root (the directory containing this file). They rebuild the numeric evidence on Linux x86-64 using CPU FP32 inference for classification and BF16 for generation. A separate cache holds public checkpoints, tokenizer files, dataset texts and large intermediate arrays. Rebuilding in a copy preserves the published example outputs for comparison.

## Environments and paths

Use Bash, Python 3.12 with venv/pip, curl, a POSIX C compiler available as `cc` with libm, and either the Z3 CLI on PATH or libz3 discoverable by the dynamic linker. The compiler is used by the TinyStories 15M benchmark. Torch is only needed by model or model-dependent scripts. Source data and weights for the three Hugging Face checkpoints, the native checkpoint and all upstream corpora occupy roughly 4.2 GiB before environments and derived arrays. Qwen2.5-1.5B-Instruct loads 1.54B parameters as FP32; serialize inference jobs if sharing a modest-memory host.

~~~bash
set -euo pipefail
export STUDY_ROOT="$(pwd -P)"
export STUDY_CACHE="$(mktemp -d -t rmsnorm-rebuild-XXXXXXXX)"
export STUDY_NUM="$STUDY_CACHE/env-numeric/bin/python"
export STUDY_LM="$STUDY_CACHE/env-lm/bin/python"
export STORIES_CACHE="$STUDY_CACHE/stories"
export MPLCONFIGDIR="$STUDY_CACHE/mpl"
export XDG_CACHE_HOME="$STUDY_CACHE/xdg"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
python3.12 -m venv "$STUDY_CACHE/env-numeric"
python3.12 -m venv "$STUDY_CACHE/env-lm"
"$STUDY_NUM" -m pip install -r requirements-research.txt numpy==2.3.5
"$STUDY_LM" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
"$STUDY_LM" -m pip install -r requirements-research.txt numpy==2.5.5
"$STUDY_LM" -c 'import torch,transformers,numpy; print(torch.__version__, transformers.__version__, numpy.__version__); assert torch.version.cuda is None'
~~~

To resume an existing rebuild, set STUDY_CACHE to its absolute path and reuse its two environments. Fresh empty caches also keep previously completed paired external arms from being mistaken for a rerun. The two NumPy versions match the numeric-artifact and Hugging Face runtime records, respectively. Deep learning scripts accept local paths for inference. Network access is needed for initial package and data downloads.

## Theory, synthetic geometry, multilayer simulation

These steps are independent of the model pipeline. The default geometry experiment draws 200,000 directions per ambient dimension, covering all five dimensions and angles; changing `--samples` or the seeds changes the released counts.

~~~bash
"$STUDY_NUM" verify_theory.py
"$STUDY_NUM" formal/check.py
"$STUDY_NUM" geometry/run_geometry.py --output geometry
"$STUDY_NUM" multilayer/propagation.py --out multilayer
"$STUDY_NUM" multilayer/certificate.py --out multilayer
~~~

The algebraic checker expects all named SMT queries to return `unsat`. The geometry suite emits two figures, exact/numerical phase rates and finite-difference checks. The propagation suite emits per-seed and aggregate tables for propagation, order and certificate diagnostics.

## Two-model primary intervention

Fetch once before parallel model jobs to avoid concurrent writes to the same partial download. The primary manifest comparison covers both weights, tokenizers, architecture configs and all four source-split files. A mismatch identifies an input that must be reacquired or reconciled before using the published labels or numbers.

~~~bash
"$STUDY_LM" models/fetch.py --cache "$STUDY_CACHE" > "$STUDY_CACHE/primary-inputs.json"
diff -u models/inputs.json "$STUDY_CACHE/primary-inputs.json"
for model in smol qwen; do
  "$STUDY_LM" models/run.py --model "$model" --cache "$STUDY_CACHE" --output models/results --threads 4 --batch 16
done
~~~

Expected artifacts are four models/results/{smol,qwen}/{sst,news}/rows.csv files and the corresponding summary.json files. Each cell contains 128 documents at eight measured doses. Four cached archives at STUDY_CACHE/measured/{model}/{task}/vectors.npz supply the arrays for model-dependent comparisons. The two model jobs write disjoint cells and can run concurrently with enough memory and cores. The two models reuse the same held-out texts within each corpus.

## Primary diagnostics, fitted baselines and causal controls

The following commands assume the primary four cells have completed. The repeated-direction gradient files are inputs to decompose.py. The layer report compares its middle layer with both the archived vectors and models/results/.../summary.json. The causal report expects the four cells under causal/results. The fitted-baseline comparator takes the **measured** subdirectory itself.

~~~bash
for model in smol qwen; do
  "$STUDY_LM" models/repeat.py --model "$model" --cache "$STUDY_CACHE" --output models/results
  "$STUDY_LM" fidelity/check.py --model "$model" --cache "$STUDY_CACHE" --out fidelity
  "$STUDY_LM" layers/run.py --model "$model" --cache "$STUDY_CACHE"
  "$STUDY_LM" causal/run_causal.py --model "$model" --cache "$STUDY_CACHE" --output causal/results
done
"$STUDY_LM" models/decompose.py --cache "$STUDY_CACHE" --output models/results
"$STUDY_LM" models/rare.py --cache "$STUDY_CACHE" --output models/results
"$STUDY_NUM" models/uncertainty.py --base models/results
"$STUDY_NUM" models/figure.py --base models/results
"$STUDY_NUM" prediction/compare.py --cache "$STUDY_CACHE/measured" --out prediction/comparison.json --repeats 2000
"$STUDY_NUM" layers/summarize.py
"$STUDY_NUM" causal/summarize.py
~~~

The four per-model diagnostic jobs can be scheduled independently once that model's two primary cells exist. Rare-event replays compare candidate cases from non-primary direction fits to actual local and terminal trajectories. The supplementary outputs document the number of unique items and the number of repeated settings separately.

## Independent native checkpoint and three-domain sentiment study

This pipeline is independent of PyTorch and of both primary checkpoints. It downloads hash-pinned public inputs, instruments and compiles the original C forward loop, checks three reference logit differences, and generates per-item predictions from the TinyStories 15M checkpoint.

~~~bash
cc --version
"$STUDY_NUM" benchmark/pilot.py
"$STUDY_NUM" benchmark/render_results.py
"$STUDY_NUM" benchmark/support.py
~~~

The pipeline writes its generated shared library, downloaded source, tokenizer, public reviews and weight file in STORIES_CACHE. Domain-split IDs, 2,304 document/direction records, and summaries stay in benchmark/. Source attribution and survey exclusions are documented there.

## Independent 1.5B instruction-model and prompt-order replication

This pipeline uses the four pinned corpus files obtained by models/fetch.py. It excludes the primary-study items and verifies the new checkpoint independently. Run the two paired prompt orders on 64 distinct held-out documents per task. The reference external run uses two CPU threads, eight documents per batch, and FP32. The external runner resumes completed cell/arm files; use the fresh output path below for an independent rebuild.

~~~bash
"$STUDY_LM" external/fetch.py --cache "$STUDY_CACHE" --manifest "$STUDY_CACHE/external-inputs.json"
diff -u external/model_manifest.json "$STUDY_CACHE/external-inputs.json"
"$STUDY_LM" external/splits.py --cache "$STUDY_CACHE" --out "$STUDY_CACHE/external-splits.csv"
diff -u external/splits.csv "$STUDY_CACHE/external-splits.csv"
"$STUDY_LM" external/replicate.py --cache "$STUDY_CACHE" --out "$STUDY_CACHE/external-rebuilt" --threads 2 --batch 8
"$STUDY_NUM" external/rank_controls.py --results "$STUDY_CACHE/external-rebuilt"
"$STUDY_NUM" external/report.py --results "$STUDY_CACHE/external-rebuilt" --out "$STUDY_CACHE/external-report.md"
~~~

Each task should have two measured arm CSVs, two arm-audit JSONs and one paired.json in its output subdirectory. Compare scientific fields in the two paired results and arm summaries with external/results; wall-time and portable-library metadata can differ.

## Initial slopes, finite decisions and layer checks

~~~bash
for model in smol qwen; do
  "$STUDY_LM" causal/initial/run_initial.py --cache "$STUDY_CACHE" --model "$model"
done
"$STUDY_NUM" causal/initial/render.py
"$STUDY_NUM" causal/initial/elasticity.py
"$STUDY_NUM" decision/decisions.py
~~~

The finite-dose and initial interventions share the residual bypass. At the edited attention input only, the frozen branch uses its unperturbed denominator. The initial contrast is evaluated at zero. The finite intervention is paired within each of 32 prompts per cell.

## Calibration, generation and evaluation

After the primary input and instruction-model fetches, run the calibration commands in [external/calibration/README.md](external/calibration/README.md) with the language-model environment active. The default analysis uses the recorded order arms. To compare newly computed arms, pass the rebuilt directory from the preceding section to the external-results option.

~~~bash
(
  cd generation
  "$STUDY_LM" corpus.py --cache "$STUDY_CACHE" --out "$STUDY_CACHE/generation-splits.csv"
  diff -u splits.csv "$STUDY_CACHE/generation-splits.csv"
  OMP_NUM_THREADS=2 "$STUDY_LM" generate.py --cache "$STUDY_CACHE"
  "$STUDY_NUM" audit.py
)
~~~

Use a fresh generation cache to start from scratch. Run [generation_eval/README.md](generation_eval/README.md) to verify the pinned judges and score the continuations. Use the published outputs.jsonl to reproduce scoring alone. The 128 prompts are the sampling units. Changing the CPU, precision or batch layout may alter greedy sequences. See [generation/README.md](generation/README.md) for the per-step fields. Use the clean checkout to check the recorded scores against their original trajectories.

## Figures

~~~bash
"$STUDY_NUM" figures/plot.py --results models/results --output figures
~~~

The script uses the analytic example at 60 degrees in Fig. 1 and the four per-dose CSV files in Figs. 2 and 3. In the model files the field q denotes the relative stabilizer eta. In the paper q denotes 1 + eta. The field t is the dose relative to the baseline residual norm. The plotting script writes three PDFs and two summary CSVs. An additional synthetic plot can be generated by the geometry step above.
