# Independent prompt-order replication on Qwen2.5-1.5B-Instruct

The extension fixes both semantic directions using one training prompt, then evaluates each held-out document twice, changing the order of the alternatives in the instruction. The behavioral target stays fixed. A reversal between orders measures sensitivity to the prompt, and each pair counts as one document. Clean classification accuracy and AUROC assess whether the chosen token pair tracks the corpus label.

## Reproduction

Retain the sibling models directory. The external replication uses its source-selection procedure to exclude the entire main-study cohort and reuses its fixed ridge specification and scalar metric functions. The released split list contains only text hashes and labels. The public upstream corpora are pinned in the sibling models/inputs.json manifest. Starting from the research-package root in a CPU environment with the dependencies recorded under models:

~~~sh
python models/fetch.py --cache "$STUDY_CACHE" > "$STUDY_CACHE/source_manifest.json"
python external/fetch.py --cache "$STUDY_CACHE" --manifest "$STUDY_CACHE/external_manifest.json"
diff external/model_manifest.json "$STUDY_CACHE/external_manifest.json"
python external/splits.py --cache "$STUDY_CACHE" --out "$STUDY_CACHE/external_splits.csv"
diff external/splits.csv "$STUDY_CACHE/external_splits.csv"
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python external/replicate.py --cache "$STUDY_CACHE" --out "$STUDY_CACHE/external_results" --threads 2 --batch 8
~~~

Set STUDY_CACHE to a writable cache directory. The first fetch also retrieves the two base checkpoints for the primary study. For an external-only run, the four data files in models/inputs.json suffice in addition to the new checkpoint. The split builder verifies these four exact hashes. The model fetch verifies each small Git blob and the SHA-256 of the 3,087,467,144-byte Git LFS object.

A canonical or swapped CSV is atomically saved when its entire paired test cohort finishes. Rerunning the same command with the same frozen settings reuses completed CSVs. Each task's paired JSON marks that task complete. Use a new output directory to repeat all measurements independently.

The primary intervention slope uses a ±0.01 central difference, and the finite positive-dose endpoint uses t=0.10. All modifications act on the final prompt token. Cached past positions are causal antecedents. The zero-dose cache check compares the clean readout from a full forward pass against its cached one-token reconstruction. Each test prompt's reported local error is the maximum over the four measured doses. The paired bootstrap preserves true-label class balance and keeps both presentations of a document together.

- Upstream checkpoint and pinned chat template: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306
- SST binary source mirror: https://github.com/clairett/pytorch-sentiment-classification/tree/457ffd83de90a9d6d472d8ffc31bbffe40a8b236/data/SST2
- AG News source mirror: https://github.com/mhjabreel/CharCnn_Keras/tree/555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv

The split excludes exact normalized texts and token-prefix collisions while preserving official source partitions. It does not establish independence of news events, remove all semantically similar reviews or audit model pretraining exposure. The two datasets and one instruct checkpoint determine the scope of the estimates. The frozen protocol and split manifest SHA-256 digests are 8e7b1d8b69ab76de95a4d858dfd94ab98790144e63e16d9294b74e1e03a67998 and dafec1b526809d1d4aeab2a4a0113630c87ad39827f26e82fedc6c179fd6d232. All four hand-formatted prompt sequences were verified token-for-token against the checkpoint's official Jinja template on an example body before reading test metrics.

The main prompt-pair outcomes were frozen in PROTOCOL.md. As an explicitly exploratory check added after seeing the first canonical sentiment arm, rank_controls.py compares smaller predicted local slope, smaller clean margin and smaller probe score as predictors of a negative endpoint slope. These fixed orientations are applied to all four arms. It reports paired AUROC differences, 2,000 class-stratified document bootstraps, defined-resample counts, and within-label estimates to diagnose pooling. Intervals are descriptive and do not adjust for multiple comparisons. An absent endpoint class makes AUROC undefined. Run python external/rank_controls.py --results "$STUDY_CACHE/external_results" before building the final summary with external/report.py.
