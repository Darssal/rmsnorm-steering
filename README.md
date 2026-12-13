# RMSNorm and activation steering

Code and data for *When does RMSNorm reverse activation steering? Exact local conditions and their reach in open language models*.

## Check the reported counts offline

From the repository root with Python 3.12, run

~~~bash
python -X utf8 verify_release.py
~~~

This check uses only the standard library. It verifies the 128 items in each primary cell, the 226 negative slopes retained under freezing, 384 continuations, 2,962 edited prediction steps and the paired scores. The four cells share 256 distinct test documents. The two scorers detected 10 and 33 declines on the 128 native continuations, with eight in common.

## Reproduce the experiments

Follow [RUNBOOK.md](RUNBOOK.md) in order for the two environments, pinned downloads, CPU settings, datasets, model runs and figures. Use a separate checkout for reruns since some commands replace result files. For the supplied results, use `sha256sum -c MANIFEST.sha256` on Linux. On Windows, use Python's UTF-8 mode. The complete model pipeline targets Linux x86-64.

| Question | Inputs, measurements and scripts |
| --- | --- |
| Which directions have a negative derivative? | [Geometry](geometry/), [symbolic checks](verify_theory.py), [solver checks](formal/) and [residual networks](multilayer/) |
| Which natural activations meet the condition? | [Primary outputs](models/results/), [layers](layers/), [numerical checks](fidelity/) and [predictions](prediction/) |
| Does freezing change the terminal slope or decision? | [Finite doses](causal/results/), [initial slopes](causal/initial/), [paired choices](decision/transitions.csv) |
| How sensitive are the results to model, domain and label order? | [Cross-domain test](benchmark/), [instruction model](external/), [calibration](external/calibration/) |
| What happens during continuation? | [Per-step traces](generation/outputs.jsonl), [scoring protocol](generation_eval/PROTOCOL.md), [scores](generation_eval/scored.csv), [example selection](qualitative/) |
| How were the figures drawn? | [Matplotlib script](figures/plot.py) and [summaries](figures/) |

## Data provenance

The tracked results contain numerical measurements, selection hashes, labels and model-generated continuations. Retrieve the original texts and weights directly from their providers with the scripts below. The manifests identify the exact revisions, checksums and file sizes. Follow the providers' terms for each input.

- [Primary manifest](models/inputs.json) and [download script](models/fetch.py) for SmolLM2-135M, Qwen2.5-0.5B, the Stanford Sentiment Treebank binary split and AG News. See [Socher et al.](https://aclanthology.org/D13-1170/) and [Zhang et al.](https://papers.neurips.cc/paper_files/paper/2015/hash/250cf8b51c773f3f8dc8b4be867a9a02-Abstract.html).
- [Instruction-model manifest](external/model_manifest.json) and [download script](external/fetch.py) for Qwen2.5-1.5B-Instruct.
- [Cross-domain inputs](benchmark/build_native.py) include the stories15M checkpoint, Karpathy's llama2.c and the [Sentiment Labelled Sentences dataset](https://doi.org/10.24432/C57604) by Dimitrios Kotzias (2015, CC BY 4.0). The split files identify source rows, de-duplication, labels and text hashes. See also [Kotzias et al.](https://doi.org/10.1145/2783258.2783380).
- [Scorer inputs](generation_eval/inputs.json) include the [fine-tuned DistilBERT checkpoint](https://doi.org/10.57967/hf/0181) and [VADER](https://doi.org/10.1609/icwsm.v8i1.14550).

The two automatic scores measure model outputs. Neither constitutes a human sentiment annotation.
