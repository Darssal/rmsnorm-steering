# Blinded continuation-only sentiment scoring

The specification in PROTOCOL.md was frozen before scoring or inspecting generated continuations. Its SHA-256 is 3f382282267cd4cefaa529c714f4739f20745bfe4b8943cf8a07a84a01b7ddad. The script verifies this digest and requires a completed external validation before analyzing the model continuations. Each unique nonempty stripped string is scored once, in a salted-hash order. Neither scorer receives any prompt, arm ID, steering information, or local slopes as input. IDs, scores and three arm assignments are joined after scoring.

## Reproduce

Start in the research package root with RUNBOOK.md's CPU PyTorch environment, a pinned benchmark/splits.csv and the generator's completed generation/outputs.jsonl. These commands use a new output directory and keep the downloaded 268 MB checkpoint outside the package.

~~~bash
mkdir -p "$STUDY_CACHE/generated-evaluation-output"
"$STUDY_LM" generation_eval/fetch.py --cache "$STUDY_CACHE/continuation-scorers" --out "$STUDY_CACHE/generated-evaluation-output/inputs.json"
diff -u generation_eval/inputs.json "$STUDY_CACHE/generated-evaluation-output/inputs.json"
"$STUDY_LM" generation_eval/score.py validate --cache "$STUDY_CACHE/continuation-scorers" --out "$STUDY_CACHE/generated-evaluation-output"
"$STUDY_LM" generation_eval/score.py score --cache "$STUDY_CACHE/continuation-scorers" --input generation/outputs.jsonl --out "$STUDY_CACHE/generated-evaluation-output"
"$STUDY_LM" generation_eval/report.py --out "$STUDY_CACHE/generated-evaluation-output"
~~~

The input contract is 128 unique prompt IDs × clean/native/frozen. Each JSONL entry carries prompt_id, arm and continuation. The native-trajectory cross-tab additionally consumes local_negative_steps and evaluated_steps. The code keeps unscorable one-empty pairs visible. Both-empty pairs are ties. All confidence intervals resample the 128 prompt IDs jointly to preserve pairing. See RESULTS.md, results.json, scored.csv, validation_scores.csv, and validation.json.

## Sources

- DistilBERT fine-tuned on SST-2, Apache 2.0. Weights, config and vocabulary are fixed at commit 714eb0fa89d2f80546fda750413ed43d93601a13. The sentiment evaluator uses the same benchmark family as the generation prefixes; it receives only unseen generated text. External labeled-domain validation is reported separately. [Model card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13)
- VADER, Hutto & Gilbert (ICWSM 2014), with the authors' punctuation, negation, capitalization, word and emoji rules. Rules and lexica fixed at commit 44fc044cd877310ee8278a0eadf34bcd50d41d06. [Source](https://github.com/cjhutto/vaderSentiment/tree/44fc044cd877310ee8278a0eadf34bcd50d41d06)
- UCI Sentiment Labelled Sentences, Kotzias et al. (KDD 2015), CC BY 4.0. External validation uses 64 examples per sentiment class in each source domain. Selected row IDs and evaluator scores enable rechecking. [Data](https://doi.org/10.24432/C57604)

inputs.json records an independently retrievable URL, upstream Git blob or content digest, SHA-256 and byte count per input. Publication artifacts include numerical outputs and code; the public pretrained evaluator is downloaded on demand.
