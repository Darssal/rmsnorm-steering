"""Render the held-out primary and sensitivity results from the recorded predictions."""
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent


def fmt(x):
    return 'undefined' if x is None or not np.isfinite(x) else f'{x:.3f}'


def ci(y, x, seed=787, draws=2000):
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        ix = rng.integers(len(y),size=len(y))
        if len(np.unique(y[ix])) == 2:
            samples.append(roc_auc_score(y[ix], x[ix]))
    if not samples:
        return 'undefined'
    return '–'.join(fmt(q) for q in np.quantile(samples,[.025,.975]))


def main():
    data = json.loads((HERE/'results.json').read_text())
    r = next(s for s in data['runs'] if (s['k'],s['seed'])==(16,7))
    with (HERE/'predictions.csv').open() as f:
        rows = [v for v in csv.DictReader(f) if v['k']=='16' and v['seed']=='7']
    def column(name):
        return np.array([float(v[name]) for v in rows])
    y, scores, gaps = column('label'), column('probe_at_0'), column('gap_at_0')
    ls, es = column('analytic_probe_slope'), column('terminal_slope')
    n = len(rows)
    clean_p = ci(y,scores)
    clean_g = ci(y,gaps)
    slope_ci = ci((es>0).astype(int),ls)
    diff = r['auc_difference_95pct']
    max_err = max(s['max_abs_local_score_error'] for s in data['runs'])
    # Secondary descriptive checks on finite positive doses.
    inc_short = column('gap_at_0.02') - gaps
    sign_short = int((np.sign(inc_short)==np.sign(es)).sum())
    ts = ['0.001','0.02','0.2','1','4']
    ids = [q for q in rows if float(q['analytic_probe_slope'])*float(q['terminal_slope'])<0]
    ids.sort(key=lambda q:q['id'])
    examples = [v['id'][:16] for v in ids[:3]]
    lines = [
        '# Cross-domain validation on IMDb', '',
        'The Amazon probe and Yelp direction use separate review domains. The primary direction uses 16 examples per class and seed 7.', '',
        f'Maximum absolute local numerical error across nine directions = {max_err:.3g}.', '',
        '| Readout | Accuracy | AUROC | 95% interval |','|---|---:|---:|---:|',
        f'| Probe | {fmt(data["probe_accuracy_imdb"])} | {fmt(data["probe_auroc_imdb"])} | {clean_p} |',
        f'| Logit gap | {fmt(data["good_bad_accuracy_imdb"])} | {fmt(data["good_bad_auroc_imdb"])} | {clean_g} |', '',
        f'For angle {r["theta_deg"]:.1f} degrees, local declines occurred on {r["predicted_local_neg"]}/{n} prompts and terminal declines on {r["actual_terminal_neg"]}/{n}. The Spearman correlation was {fmt(r["spearman_local_slope_vs_terminal"])}. The sign at dose 0.02 agreed with the initial sign on {sign_short}/{n} prompts.', '',
        f'Local-slope AUROC for terminal increases = {fmt(r["auc_local_slope_predicts_terminal_positive"])} (95% interval {slope_ci}). The paired difference interval relative to the negative initial score is {diff}.', '',
        '| Relative dose | Terminal declines | Median change |','|---:|---:|---:|']
    for t in ts:
        change = column('gap_at_'+t) - gaps
        lines.append(f'| {t} | {int((change<0).sum())}/{n} | {np.median(change):.4f} |')
    lines += ['', '## Sensitivity on the same 256 test reviews', '',
              '| k | Seed | Angle | Local declines | Terminal declines | AUROC | Always-positive accuracy |',
              '|---:|---:|---:|---:|---:|---:|---:|']
    for s in data['runs']:
        lines.append(f'| {s["k"]} | {s["seed"]} | {s["theta_deg"]:.1f}° | {s["predicted_local_neg"]} | {s["actual_terminal_neg"]} | {fmt(s["auc_local_slope_predicts_terminal_positive"])} | {fmt(s["majority_always_positive_accuracy"])} |')
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf8',newline='\n')

if __name__ == '__main__':
    main()
