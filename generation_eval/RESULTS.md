# Continuation sentiment outcomes

Each row below compares two independently decoded continuations for the same prompt. Material decline means a drop of at least 0.10 on a fixed 0–1 score. For the primary DistilBERT classifier this is a positive-class probability; for VADER it is a rescaled compound lexicon score. The denominator consists of scoreable paired prompts.

| Scorer | UCI reviews | Macro AUROC | Macro accuracy |
|---|---:|---:|---:|
| distilbert | 384 | 0.986 | 0.938 |
| vader | 384 | 0.920 | 0.844 |

| Contrast (first minus second) | Scorer | Material decline | Decline rate [95% CI] | Mean change [95% CI] | Median change [95% CI] |
|---|---|---:|---:|---:|---:|
| native – clean | distilbert | 10/128 | 0.078 [0.039, 0.125] | -0.017 [-0.079, 0.042] | -1.3e-05 [-3.7e-05, -3e-07] |
| native – clean | vader | 33/128 | 0.258 [0.188, 0.336] | -0.013 [-0.046, 0.021] | 0.000 [-0.031, 0.000] |
| frozen – clean | distilbert | 8/128 | 0.062 [0.023, 0.109] | 0.005 [-0.055, 0.063] | -4e-06 [-2.2e-05, 0.000] |
| frozen – clean | vader | 29/128 | 0.227 [0.156, 0.305] | -0.014 [-0.049, 0.019] | 0.000 [-0.021, 0.000] |
| native – frozen | distilbert | 4/128 | 0.031 [0.008, 0.062] | -0.022 [-0.059, 0.008] | 0.000 [0.000, 0.000] |
| native – frozen | vader | 14/128 | 0.109 [0.055, 0.164] | 0.002 [-0.019, 0.021] | 0.000 [0.000, 0.000] |

The intervals in the table are pointwise 95% bootstrap intervals from 10,000 paired prompt resamples. Wilson intervals for rates, bounds for single-empty pairs, and the neutral-empty sensitivity are in results.json.

| Scorer | Native-only decline vs clean | Decline under both | Frozen-only decline vs clean | Neither | Paired native − frozen decline-rate difference [95% CI] |
|---|---:|---:|---:|---:|---:|
| distilbert | 3 | 7 | 1 | 117 | 0.016 [-0.016, 0.047] |
| vader | 7 | 26 | 3 | 92 | 0.031 [-0.016, 0.078] |

| Contrast | Identical continuations | Both empty | DistilBERT and VADER both call decline | DistilBERT only | VADER only | Neither |
|---|---:|---:|---:|---:|---:|---:|
| native – clean | 7 | 0 | 8 | 2 | 25 | 93 |
| frozen – clean | 8 | 0 | 6 | 2 | 23 | 97 |
| native – frozen | 77 | 0 | 2 | 2 | 12 | 112 |

Across 128 prompts there were 299 unique nonempty continuations. Clean/native/frozen empty counts were 0/0/0.

On native generation paths, 0/2962 evaluated steps had a negative initial local derivative. 0 prompts had at least one such step; 0 paths had unavailable statistics. Among scoreable native-versus-clean pairs, 10 material primary-score declines occurred with no observed local-negative step and 0 with at least one observed local-negative step.

The validity check uses complete independently labeled reviews. Short, fragmentary generated text can be judged differently by the classifier, rule-based system and human readers. Two machine scores on one checkpoint, dose and greedy-decoding protocol cannot establish human-rated sentiment or generalization to other decoders. Once generated paths diverge, subsequent model states differ. The frozen-denominator arm modifies the selected operation on its own realized path.
