"""Evaluate a sufficient sign certificate for a pre-norm residual chain."""
import argparse
from pathlib import Path

import numpy as np

from propagation import block_tangent, datasets, norm, normalized_tangent, unit, write_csv


def evaluate():
    d, n, depth = 32, 256, 8
    c = np.eye(d)[0]
    v = .5 * c + np.sqrt(.75) * np.eye(d)[1]
    rows = []
    for seed in range(1901, 1921):
        rng = np.random.default_rng(seed)
        inputs = datasets(rng, n, d)
        weights = rng.normal(size=(depth, d, d)) / np.sqrt(d)
        spectral = np.linalg.norm(weights, ord=2, axis=(1, 2))
        for name, x0 in inputs.items():
            local = normalized_tangent(x0, v) @ c
            for scale in (.01, .05, .25, 1.0):
                x, dx = x0.copy(), np.broadcast_to(v, x0.shape).copy()
                drift = np.zeros(n)
                for layer, (w, op) in enumerate(zip(weights, spectral), start=1):
                    k = scale * op / norm(x)[:, 0]
                    transverse = norm(v - unit(x) * (unit(x) @ v)[:, None])[:, 0]
                    drift = (1 + k) * drift + k * transverse
                    x, dx = block_tangent(x, dx, scale * w, outer=False)
                    h = unit(x)
                    projected_c = c - h * (h @ c)[:, None]
                    skip = projected_c @ v
                    radius = norm(projected_c)[:, 0] * drift
                    truth = normalized_tangent(x, dx) @ c
                    certifies_skip = np.abs(skip) > radius
                    agrees = local * skip > 0
                    preserved = certifies_skip & agrees
                    flipped = certifies_skip & ~agrees
                    exact_raw = truth * norm(x)[:, 0]
                    assert np.all(np.abs(exact_raw - skip) <= radius + 2.e-14)
                    assert np.all(truth[preserved] * local[preserved] > 0)
                    assert np.all(truth[flipped] * local[flipped] < 0)
                    if layer in (1, 2, 4, 8):
                        rows.append(dict(seed=seed, inputs=name, strength=scale, depth=layer,
                                         total=n, certified_preserved=int(sum(preserved)),
                                         certified_reversals=int(sum(flipped)),
                                         local_negative=int(sum(local < 0)),
                                         certified_negative_preserved=int(sum(preserved & (local < 0))),
                                         true_reversals=int(sum(truth * local < 0))))
    return rows


def aggregate(rows):
    groups = {}
    for row in rows:
        key = (row["inputs"], row["strength"], row["depth"])
        groups.setdefault(key, []).append(row)
    aggregated = []
    for key, cluster in sorted(groups.items()):
        fields = ["total", "certified_preserved", "certified_reversals", "local_negative",
                  "certified_negative_preserved", "true_reversals"]
        counts = np.array([[r[field] for field in fields] for r in cluster])
        total, preserved, flipped, local_neg, kept_neg, true_flip = counts.sum(axis=0)
        resamples = np.random.default_rng(82719).integers(0, len(cluster), (2000, len(cluster)))
        boot = counts[resamples].sum(axis=1)
        cover_lo, cover_hi = np.percentile(boot[:, 1] / boot[:, 0], [2.5, 97.5])
        aggregated.append(dict(inputs=key[0], strength=key[1], depth=key[2], total=total,
                               preserved_fraction=preserved/total, cover_ci_lo=cover_lo,
                               cover_ci_hi=cover_hi, certified_reversal_fraction=flipped/total,
                               negative_preserved_fraction=kept_neg/local_neg if local_neg else None,
                               observed_reversal_fraction=true_flip/total))
    return aggregated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    c = np.array([1., 0.])
    v = np.array([.5, np.sqrt(.75)])
    x = np.array([np.cos(-.01), np.sin(-.01)])
    y = x + np.array([0., .1])
    assert normalized_tangent(x, v) @ c > 0
    assert normalized_tangent(y, v) @ c < 0
    rows = evaluate()
    write_csv(out / "certificate_by_seed.csv", rows)
    write_csv(out / "certificate_summary.csv", aggregate(rows))

