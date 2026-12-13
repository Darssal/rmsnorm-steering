"""Synthetic stress tests of the propagation of local RMSNorm steering derivatives."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)


def unit(x):
    return x / norm(x)


def normalized_tangent(x, dx):
    u = unit(x)
    return (dx - u * np.sum(u * dx, axis=-1, keepdims=True)) / norm(x)


def block(x, weight, outer):
    z = x + unit(x) @ weight.T
    return unit(z) if outer else z


def block_tangent(x, dx, weight, outer):
    z = x + unit(x) @ weight.T
    dz = dx + normalized_tangent(x, dx) @ weight.T
    if outer:
        return unit(z), normalized_tangent(z, dz)
    return z, dz


def run_network(x0, c, v, weights, outer, repeated, step, check_n, depths):
    local = normalized_tangent(x0, v) @ c
    x = x0.copy()
    dx = np.zeros_like(x)
    plus = x0[:check_n].copy()
    minus = plus.copy()
    rows = []
    for i, w in enumerate(weights, start=1):
        if i == 1 or repeated:
            dx += norm(x) * v
            plus += step * norm(plus) * v
            minus -= step * norm(minus) * v
        x, dx = block_tangent(x, dx, w, outer)
        plus, minus = block(plus, w, outer), block(minus, w, outer)
        if i not in depths:
            continue
        downstream = normalized_tangent(x, dx) @ c
        fd = ((unit(plus) - unit(minus)) @ c) / (2 * step)
        err = float(np.max(np.abs(fd - downstream[:check_n])))
        # Ground truth is the sign of the derivative at the ENDPOINT.
        pred_neg, actual_neg = local < 0, downstream < 0
        rows.append(dict(depth=i, true_neg=int(sum(pred_neg & actual_neg)),
                         false_neg=int(sum(~pred_neg & actual_neg)),
                         true_pos=int(sum(~pred_neg & ~actual_neg)),
                         false_pos=int(sum(pred_neg & ~actual_neg)),
                         max_abs_fd_error=err))
    return rows


def datasets(rng, n, d):
    isotropic = unit(rng.normal(size=(n, d)))
    angles = rng.uniform(0, 2 * np.pi, n)
    plane = np.zeros((n, d))
    plane[:, 0], plane[:, 1] = np.cos(angles), np.sin(angles)
    orth = rng.normal(size=(n, d))
    orth[:, :2] = 0
    # Fixed 90% projection energy deliberately enriches the theoretical cones.
    enriched = np.sqrt(.90) * plane + np.sqrt(.10) * unit(orth)
    return {"isotropic": isotropic, "plane_enriched": enriched}


def evaluate_counts(tn, fn, tp, fp):
    total = tn + fn + tp + fp
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "accuracy": (tn + tp) / total,
            "always_positive_accuracy": (tp + fp) / total,
            "balanced_accuracy": .5 * (tn / (tn + fn) + tp / (tp + fp)),
            "local_negative_precision": tn / (tn + fp),
            "local_negative_recall": tn / (tn + fn),
            "endpoint_negative_rate": (tn + fn) / total,
            "initial_negative_rate": (tn + fp) / total,
        }


def summarize(rows):
    pooled = {}
    for row in rows:
        key = (row["inputs"], row["architecture"], row["injection"], row["strength"], row["depth"])
        pooled.setdefault(key, []).append(row)
    result = []
    for key, trials in sorted(pooled.items()):
        counts = np.array([[t[k] for k in ("true_neg", "false_neg", "true_pos", "false_pos")]
                           for t in trials])
        rng = np.random.default_rng(82719)
        resamples = rng.integers(0, len(trials), (2000, len(trials)))
        estimate = evaluate_counts(*counts.sum(axis=0))
        samples = evaluate_counts(*counts[resamples].sum(axis=1).T)
        row = dict(zip(("inputs", "architecture", "injection", "strength", "depth"), key))
        row["max_abs_fd_error"] = max(t["max_abs_fd_error"] for t in trials)
        for metric, point in estimate.items():
            values = samples[metric]
            row[metric] = float(point) if np.isfinite(point) else None
            # Suppress percentile intervals when resamples with undefined metric exist.
            lo, hi = np.percentile(values, [2.5, 97.5]) if np.isfinite(values).all() else (None, None)
            row[metric + "_lo"], row[metric + "_hi"] = lo, hi
        result.append(row)
    return result


def order_experiment():
    rng = np.random.default_rng(104729)
    x, p, q = unit(rng.normal(size=(3, 2048, 32)))
    rows = []
    for s in (.4, .2, .1, .05, .025, .0125, .00625):
        # Distinct interventions share dose s; reversing swaps both vector and dose.
        pq = unit(unit(x+s*p) + s*q)
        qp = unit(unit(x+s*q) + s*p)
        closed_pq = unit(x + s*p + s*norm(x+s*p)*q)
        closed_qp = unit(x + s*q + s*norm(x+s*q)*p)
        bracket = np.sum(x*p, axis=1, keepdims=True)*q - np.sum(x*q, axis=1, keepdims=True)*p
        err = np.max(np.abs((pq-qp) - (closed_pq-closed_qp)))
        rows.append(dict(dose=s, mean_gap=float(norm(pq-qp).mean()),
                         mean_quadratic_residual=float(norm((pq-qp)/s**2-bracket).mean()),
                         max_exact_component_error=float(err),
                         max_no_intermediate_norm_gap=float(norm(unit((x+s*p)+s*q)-unit((x+s*q)+s*p)).max())))
    return rows


def check_sign_reversals():
    c = np.array([1., 0.])
    v = np.array([.5, np.sqrt(.75)])
    x = unit(c + v)
    projector = np.eye(2) - np.outer(x, x)
    for outer in (True, False):
        z, dz = block_tangent(x, v, -2 * projector, outer)
        np.testing.assert_allclose(normalized_tangent(z, dz) @ c,
                                   -(normalized_tangent(x, v) @ c), atol=2.e-15)
        for delta in (1.e-2, -1.e-2, 1.e-4, -1.e-4):
            w = np.array([[0., 0.], [delta, 0.]])
            z, dz = block_tangent(c, v, w, outer)
            exact = (v[0]*delta**2 - v[1]*delta) / (1+delta**2)**1.5
            np.testing.assert_allclose(normalized_tangent(z, dz) @ c, exact, atol=3.e-16)
            phi = -delta/10
            start = np.array([np.cos(phi), np.sin(phi)])
            local = normalized_tangent(start, v) @ c
            z, dz = block_tangent(start, v, w, outer)
            assert local * (normalized_tangent(z, dz) @ c) < 0


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(1901, 1921))
    d, n, step = 32, 256, 1.e-5
    depths, scales = (1, 2, 4, 8), (0., .25, 1.)
    c = np.eye(d)[0]
    v = .5*c + np.sqrt(.75)*np.eye(d)[1]
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        cases = datasets(rng, n, d)
        weights = rng.normal(size=(max(depths), d, d)) / np.sqrt(d)
        for dataset, x in cases.items():
            local_formula = (c @ v) - (x @ c)*(x @ v)
            np.testing.assert_allclose(local_formula, normalized_tangent(x, v) @ c, atol=2.e-15)
            for outer in (True, False):
                for repeated in (True, False):
                    for scale in scales:
                        results = run_network(x, c, v, weights*scale, outer, repeated, step, 8, depths)
                        for r in results:
                            rows.append(dict(seed=seed, inputs=dataset,
                                             architecture="outer_normalized" if outer else "pre_norm",
                                             injection="repeated" if repeated else "once",
                                             strength=scale, **r))
    check_sign_reversals()
    summary, order = summarize(rows), order_experiment()
    max_fd = max(row["max_abs_fd_error"] for row in rows)
    assert max_fd < 2.e-5
    assert all(s["accuracy"] == 1 for s in summary if s["strength"] == 0)
    assert max(r["max_exact_component_error"] for r in order) < 2.e-14
    assert max(r["max_no_intermediate_norm_gap"] for r in order) < 2.e-14
    assert order[-1]["mean_quadratic_residual"] < .1*order[1]["mean_quadratic_residual"]
    write_csv(args.out / "propagation_by_seed.csv", rows)
    write_csv(args.out / "propagation_summary.csv", summary)
    write_csv(args.out / "order_effect.csv", order)
    config = dict(numpy=np.__version__, seeds=seeds, bootstrap_replicates=2000,
                  bootstrap_seed=82719, unit="random network and prompt sample",
                  sample_per_input_distribution_per_seed=n, d=d, alignment=float(c @ v),
                  plane_fraction=.9, depths=depths, strengths=scales,
                  fd_probe_inputs_per_seed_per_condition=8, fd_step=step,
                  max_abs_fd_error=max_fd, epsilon=0, dtype="float64", order_seed=104729)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()

