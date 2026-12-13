"""Render frozen generation comparisons and their limitations from paired JSON metrics."""
import argparse
import json
from pathlib import Path
P=Path(__file__).resolve().parent

def number(x):
    return f'{x:.2g}' if 0 < abs(x) < .0005 else f'{x:.3f}'


def span(v):
    if v['ci95'] is None:return 'undefined'
    return f'{number(v["estimate"])} [{number(v["ci95"][0])}, {number(v["ci95"][1])}]'

def main(root):
    j=json.loads((root/'results.json').read_text());val=json.loads((root/'validation.json').read_text())
    lines=['# Continuation sentiment outcomes','',
           'Each row below compares two independently decoded continuations for the same prompt. Material decline means a drop of at least 0.10 on a fixed 0–1 score. For the primary DistilBERT classifier this is a positive-class probability; for VADER it is a rescaled compound lexicon score. The denominator consists of scoreable paired prompts.','',
           '| Scorer | UCI reviews | Macro AUROC | Macro accuracy |','|---|---:|---:|---:|']
    for m in ('distilbert','vader'):
        v=val['metrics'][m];lines.append(f'| {m} | {val["n"]} | {v["macro_auc"]:.3f} | {v["macro_accuracy"]:.3f} |')
    lines+=['','| Contrast (first minus second) | Scorer | Material decline | Decline rate [95% CI] | Mean change [95% CI] | Median change [95% CI] |','|---|---|---:|---:|---:|---:|']
    for pair,pairinfo in j['pairs'].items():
        for m in ('distilbert','vader'):
            r=pairinfo[m]
            lines.append(f'| {pair.replace("_minus_"," – ")} | {m} | {r["declines"]}/{r["scoreable"]} | {span(r["rate"])} | {span(r["mean"])} | {span(r["median"])} |')
    lines+=['','The intervals in the table are pointwise 95% bootstrap intervals from 10,000 paired prompt resamples. Wilson intervals for rates, bounds for single-empty pairs, and the neutral-empty sensitivity are in results.json.','',
            '| Scorer | Native-only decline vs clean | Decline under both | Frozen-only decline vs clean | Neither | Paired native − frozen decline-rate difference [95% CI] |','|---|---:|---:|---:|---:|---:|']
    for m in ('distilbert','vader'):
        r=j['joint'][m]
        lines.append(f'| {m} | {r["native_only"]} | {r["both"]} | {r["frozen_only"]} | {r["neither"]} | {span(r["native_minus_frozen_risk_difference"])} |')
    lines+=['','| Contrast | Identical continuations | Both empty | DistilBERT and VADER both call decline | DistilBERT only | VADER only | Neither |','|---|---:|---:|---:|---:|---:|---:|']
    for pair,p in j['pairs'].items():
        a=j['agreement'][pair]
        lines.append(f'| {pair.replace("_minus_"," – ")} | {p["identical"]} | {p["both_empty"]} | {a["both_decline"]} | {a["distilbert_only"]} | {a["vader_only"]} | {a["neither"]} |')
    g=j['native_geometry']; groups=g['crosstab']; n=j['n_prompts']
    lines+=['',f'Across {n} prompts there were {j["unique_nonempty"]} unique nonempty continuations. Clean/native/frozen empty counts were '+
            '/'.join(str(j['empty_by_arm'][arm]) for arm in ('clean','native','frozen'))+'.',
            '',f'On native generation paths, {g["negative_steps"]}/{g["total_evaluated_steps"]} evaluated steps had a negative initial local derivative. {g["paths_with_any_local_negative"]} prompts had at least one such step; {g["path_stat_unavailable"]} paths had unavailable statistics. Among scoreable native-versus-clean pairs, '+str(groups['any_local_negative=False,material_decline=True'])+' material primary-score declines occurred with no observed local-negative step and '+str(groups['any_local_negative=True,material_decline=True'])+' with at least one observed local-negative step.',
            '', 'The validity check uses complete independently labeled reviews. Short, fragmentary generated text can be judged differently by the classifier, rule-based system and human readers. Two machine scores on one checkpoint, dose and greedy-decoding protocol cannot establish human-rated sentiment or generalization to other decoders. Once generated paths diverge, subsequent model states differ. The frozen-denominator arm modifies the selected operation on its own realized path.', '']
    (root/'RESULTS.md').write_text('\n'.join(lines))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=P)
    main(p.parse_args().out)
