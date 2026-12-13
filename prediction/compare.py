"""Evaluate two fitted readouts on real, held-out intervention outcomes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr


def roc_area(y, score):
    count = np.count_nonzero(y)
    if not 0 < count < len(y):
        return None
    return float((rankdata(score)[y].sum() - count * (count + 1) / 2) /
                 (count * (len(y) - count)))


def paired_differences(y, scores, repeats):
    positives, negatives = np.flatnonzero(y), np.flatnonzero(~y)
    if not len(positives) or not len(negatives):
        return {}
    rng = np.random.default_rng(4187)
    resamples = []
    for _ in range(repeats):
        rows = np.r_[rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
        areas = [roc_area(y[rows], value[rows]) for value in scores]
        resamples.append([areas[0] - areas[1], areas[0] - areas[2]])
    return dict(zip(['geometric_minus_decoder', 'geometric_minus_clean_score'],
                    np.quantile(resamples, [.025, .975], axis=0).T.tolist()))


def finite_slope(gap, doses):
    high = np.flatnonzero(doses == min(doses[doses > 0])).item()
    left = np.flatnonzero(np.isclose(doses, -doses[high]))
    low = left.item() if len(left) else np.flatnonzero(doses == 0).item()
    return (gap[:, high] - gap[:, low]) / (doses[high] - doses[low]), [doses[low], doses[high]]


def analyze(path, repeats):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    train = d['role'] == 'probe'
    idx = d['test']
    assert np.all(d['role'][idx] == 'test')
    assert set(d['id'][idx]).isdisjoint(d['id'][train])
    z = d['z'].astype(float)
    y = d['baseline_gap'].astype(float)
    design = z[train] - z[train].mean(0)
    kernel = design @ design.T
    penalty = np.trace(kernel) / len(kernel) * .1
    weights = design.T @ np.linalg.solve(kernel + penalty * np.eye(len(kernel)), y[train] - y[train].mean())
    fitted = y[train].mean() + (z[idx] - z[train].mean(0)) @ weights
    clean_r2 = 1 - ((y[idx] - fitted) ** 2).sum() / ((y[idx] - y[idx].mean()) ** 2).sum()
    h = d['h'][idx].astype(float)
    radius = np.linalg.norm(h, axis=1)
    width = h.shape[1]
    x = h / radius[:, None]
    v = d['v'].astype(float)
    c = d['c'].astype(float)
    b = c @ v
    a = x @ c
    u = x @ v
    eta = width * float(d['norm_epsilon']) / radius ** 2
    q = 1 + eta
    action = (q[:, None] * v - u[:, None] * x) / q[:, None] ** 1.5
    geom = action @ c
    decoder = (action * d['gamma'] * np.sqrt(width)) @ weights
    terminal, interval = finite_slope(d['gap'], d['t'])
    negative = terminal < 0
    rank_scores = [-geom, -decoder, z[idx] @ d['w']]
    necessary = np.zeros(len(x), dtype=bool)
    if 0 < b < 1:
        orthogonal = (c - b*v)/np.sqrt(1 - b*b)
        energy = u ** 2 + (x @ orthogonal) ** 2
        necessary = energy > 2*b*q/(1+b)
    else:
        energy = np.full(len(x), np.nan)
    local = geom < 0
    matrix = dict(local_and_terminal_negative=int(np.sum(local & negative)),
                  local_only=int(np.sum(local & ~negative)), terminal_only=int(np.sum(~local & negative)),
                  both_nonnegative=int(np.sum(~local & ~negative)))
    return dict(cell=path.parent.parent.name + '/' + path.parent.name, n_train=int(train.sum()), n_test=len(x),
                ids_unique=int(len(set(d['id'][idx]))), acute=bool(0<b<1), b=float(b), eta_max=float(eta.max()),
                nearest_interval=[float(j) for j in interval], clean_decoder_r2=float(clean_r2), ridge_penalty=float(penalty),
                event_count=int(negative.sum()), zero_count=int((terminal == 0).sum()),
                plane_energy_max=float(energy.max()) if 0<b<1 else None,
                necessary_count=int(necessary.sum()) if 0<b<1 else None,
                epsilon_flips=int(np.sum(local != (b - a*u < 0))), confusion=matrix,
                auc=dict(zip(['geometric','decoder','clean_score'],[roc_area(negative,s) for s in rank_scores])),
                auc_diff_ci=paired_differences(negative,rank_scores,repeats),
                sign_accuracy=dict(always_increase=float((~negative).mean()), geometric=float((local==negative).mean()),
                                   decoder=float(((decoder<0)==negative).mean())),
                spearman_with_terminal={key:float(spearmanr(value,terminal).statistic)
                                        for key,value in [('geometric',geom),('decoder',decoder)]},
                terminal_slope_range=[float(terminal.min()),float(terminal.max())])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=2000)
    args = p.parse_args()
    files = sorted(args.cache.glob('*/*/vectors.npz'))
    if not files:
        p.error('No measured cell archives were found.')
    out = [analyze(path, args.repeats) for path in files]
    args.out.write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    for r in out:
        print(r['cell'],r['n_test'],r['event_count'],r['necessary_count'],{k:round(v,3) if v is not None else None for k,v in r['auc'].items()})


if __name__ == '__main__':
    main()
