"""Reproduce the epsilon=0 isotropic-sphere experiment and its two figures."""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.stats import beta, binomtest

PHASES = ("backfire", "dip", "overshoot", "gain")
LABELS = ("I   Backfire", "II   Dip, then recover", "III   Overshoot", "IV   Gain")
COLORS = ("#A83147", "#B66411", "#376BB1", "#177D68")
DIMS = (2, 3, 8, 32, 128)
ANGLES = (15, 30, 45, 60, 75)
NAT = "#253241"


def vector_pair(degrees):
    half = np.deg2rad(degrees / 2)
    concept = np.array([np.cos(half), np.sin(half)])
    steering = np.array([np.cos(half), -np.sin(half)])
    return concept, steering


def slopes(directions, degrees):
    c, v = vector_pair(degrees)
    a = directions[..., :2] @ c
    u = directions[..., :2] @ v
    b = np.cos(np.deg2rad(degrees))
    return b - a * u, b * u - a


def label_phase(intercept, slope):
    # Sets with an exact zero are displayed via separate boundaries in Figure 1.
    return np.where(intercept < 0, np.where(slope < 0, 0, 1), np.where(slope < 0, 2, 3))


def exact_negative(dimension, degrees):
    """Total mass of phases I and II. Conditional integration over the plane angle."""
    theta = np.deg2rad(degrees)
    if dimension == 2:
        return theta / np.pi
    b = np.cos(theta)
    peak = np.tan(theta / 2) ** 2

    def integrand(phi):
        # cos(2phi)-cos(theta) evaluated without cancellation at the endpoint.
        delta = 2 * np.sin(theta / 2 + phi) * np.sin(theta / 2 - phi)
        survival_base = delta / (np.cos(2 * phi) + b)
        return max(0., survival_base / peak) ** ((dimension - 2) / 2)

    scaled, _ = quad(integrand, 0, theta / 2, epsabs=1e-12, epsrel=1e-12)
    return (2 / np.pi) * peak ** ((dimension - 2) / 2) * scaled


def exact_interval(hits, n):
    """Two-sided 95% exact binomial interval, including zero-count samples."""
    low = 0. if hits == 0 else beta.ppf(.025, hits, n - hits + 1)
    high = 1. if hits == n else beta.ppf(.975, hits + 1, n - hits)
    return low, high


def simulate(n, seed, batch):
    # Share prompt directions across angles within a dimension to enable paired comparisons.
    rows = []
    for d, stream in zip(DIMS, np.random.SeedSequence(seed).spawn(len(DIMS))):
        rng = np.random.default_rng(stream)
        counts = np.zeros((len(ANGLES), 4), dtype=int)
        for start in range(0, n, batch):
            h = rng.standard_normal((min(batch, n - start), d))
            h /= np.linalg.norm(h, axis=1, keepdims=True)
            for i, deg in enumerate(ANGLES):
                phase = label_phase(*slopes(h, deg))
                counts[i] += np.bincount(phase, minlength=4)
        for deg, four in zip(ANGLES, counts):
            neg = exact_negative(d, deg)
            expected = (neg / 2, neg / 2, (1 - neg) / 2, (1 - neg) / 2, neg)
            labels = (*PHASES, "negative_initial")
            for phase, k, p in zip(labels, (*four, four[0] + four[1]), expected):
                hits = int(k)
                lo, hi = exact_interval(hits, n)
                rows.append(dict(dimension=d, theta_deg=deg, phase=phase, n=n,
                                 hits=hits, observed=hits / n, ci95_low=lo, ci95_high=hi,
                                 theoretical=p, exact_binomial_p=binomtest(hits, n, p).pvalue))
            assert sum(four) == n
    return rows


def conditional_simulation(n, seed):
    """Sample the exact sphere law restricted to a necessary trigger for the event."""
    configs = [(d, deg) for d in DIMS if d > 2 for deg in ANGLES]
    streams = np.random.SeedSequence(seed).spawn(len(configs))
    records = []
    for (d, deg), stream in zip(configs, streams):
        rng = np.random.default_rng(stream)
        shape = (d - 2) / 2
        remaining = np.tan(np.deg2rad(deg / 2)) ** 2
        # If Z denotes squared plane radius, 1-Z has CDF x^shape.
        # Negative initial slope requires 1-Z < remaining.
        support_mass = remaining ** shape
        z = 1 - remaining * rng.random(n) ** (1 / shape)
        phi = rng.uniform(-np.pi, np.pi, size=n)
        projected = np.sqrt(z)[:, None] * unit_plane(phi)
        A, _ = slopes(projected, deg)
        hits = int(np.count_nonzero(A < 0))
        lo, hi = exact_interval(hits, n)
        expected = exact_negative(d, deg)
        records.append(dict(dimension=d, theta_deg=deg, n_conditional=n, conditional_hits=hits,
                            support_mass=support_mass, estimated=support_mass * hits / n,
                            ci95_low=support_mass * lo, ci95_high=support_mass * hi,
                            theoretical=expected,
                            exact_binomial_p=binomtest(hits, n, expected / support_mass).pvalue))
    return records


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def derivative_check(seed):
    # Direct vector projections, central differences, independent isotropic draws.
    rng = np.random.default_rng(seed)
    largest_error = 0.
    count = 0
    for d in DIMS:
        h = rng.standard_normal((240, d))
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        for deg in ANGLES:
            c = np.zeros(d)
            v = np.zeros(d)
            c[:2], v[:2] = vector_pair(deg)
            u = h @ v
            A, B = slopes(h, deg)
            for t in (0., .15, .6, 1., 3.):
                # Near-cancelling vectors are ill-conditioned in finite differences.
                keep = np.linalg.norm(h + t * v, axis=1) > .1
                def score(dt):
                    shifted = h[keep] + (t + dt) * v
                    return (shifted @ c) / np.linalg.norm(shifted, axis=1)
                step = 1e-6
                numeric = (score(step) - score(-step)) / (2 * step)
                analytic = (A[keep] + B[keep] * t) / (1 + 2 * u[keep] * t + t ** 2) ** 1.5
                largest_error = max(largest_error, np.max(abs(analytic - numeric)))
                count += int(keep.sum())
    assert largest_error < 1e-6
    return {"direct_finite_difference_pairs": count, "max_absolute_error": largest_error,
            "step": 1e-6, "exclude_shifted_norm_at_most": .1}


def set_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": NAT,
                         "text.color": NAT, "axes.edgecolor": "#83909A", "xtick.color": NAT,
                         "ytick.color": NAT, "font.size": 9, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "legend.fontsize": 8, "pdf.fonttype": 42})


def unit_plane(angle):
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def panel_title(ax, title):
    ax.set_title(title, loc="left", pad=8)


def draw_circle(ax, deg, reps):
    cuts = np.linspace(-np.pi, np.pi, 1801)
    points = unit_plane(cuts)
    labels = label_phase(*slopes(unit_plane((cuts[:-1] + cuts[1:]) / 2), deg))
    breaks = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
    for first, last in zip(breaks, breaks[1:]):
        arc = points[first:last + 1]
        ax.plot(*arc.T, color=COLORS[labels[first]], lw=8, solid_capstyle="butt")
    c, v = vector_pair(deg)
    ax.plot([-1.05, 1.05], [0, 0], color="#B5BEC5", lw=.8, ls=":")
    for arrow, label in ((c, r"$c$"), (v, r"$v$")):
        ax.annotate("", .88 * arrow, (0, 0), arrowprops=dict(arrowstyle="-|>", color=NAT, lw=1.25))
        xy = .73 * arrow + np.array([-.1, .12 * np.sign(arrow[1])])
        ax.text(*xy, label, ha="center", va="center")
    for p, angle in enumerate(reps):
        xy = unit_plane(np.deg2rad(angle))
        ax.scatter(*xy, c="white", edgecolors=COLORS[p], s=34, zorder=4, linewidth=1.5)
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.axis("off")


def draw_sphere(ax, deg):
    # Orthographic viewing frame in bisector coordinates.
    n = np.array([.08, .45, .89])
    n /= np.linalg.norm(n)
    right = np.array([1., 0., 0.]) - n * n[0]
    right /= np.linalg.norm(right)
    up = np.cross(n, right)
    z = np.linspace(-1.006, 1.006, 1250)
    x, y = np.meshgrid(z, z)
    radius2 = x*x + y*y
    mask = radius2 <= 1
    depth = np.sqrt(np.maximum(1 - radius2, 0))
    h = x[..., None] * right + y[..., None] * up + depth[..., None] * n
    A, B = slopes(h, deg)
    labels = label_phase(A, B)
    base = np.array([to_rgb(color) for color in COLORS])[labels]
    rgb = .15 + .85 * base
    rgb *= (.78 + .2 * depth + .02 * y)[..., None]
    ax.imshow(np.dstack([rgb, mask.astype(float)]), origin="lower", extent=[z[0], z[-1], z[0], z[-1]],
              interpolation="nearest")
    ax.contour(x, y, np.ma.masked_where(~mask, A), levels=[0], colors="white", linewidths=1)
    ax.contour(x, y, np.ma.masked_where(~mask, B), levels=[0], colors="white", linewidths=1)
    t = np.linspace(-np.pi, np.pi, 721)
    for phi in (-60, -30, 0, 30, 60):
        p = np.deg2rad(phi)
        curve = np.c_[np.cos(p)*np.cos(t), np.cos(p)*np.sin(t), np.full_like(t, np.sin(p))]
        curve[curve @ n < 0] = np.nan
        ax.plot(curve @ right, curve @ up, lw=.45, color="white", alpha=.52)
    for angle in np.arange(0, 180, 30):
        p = np.deg2rad(angle)
        curve = np.c_[np.cos(t)*np.cos(p), np.cos(t)*np.sin(p), np.sin(t)]
        curve[curve @ n < 0] = np.nan
        ax.plot(curve @ right, curve @ up, lw=.45, color="white", alpha=.52)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#596D75", lw=.55))
    ax.set_aspect("equal")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.axis("off")


def finish_figure(fig, output, name):
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight", pad_inches=.11,
                metadata={"Creator": "run_geometry.py", "CreationDate": None, "ModDate": None})
    fig.savefig(output / (name + ".png"), bbox_inches="tight", dpi=220, pad_inches=.11)
    plt.close(fig)


def phase_figure(output):
    deg = 60
    representatives = (0, 180, 100, -110)
    fig = plt.figure(figsize=(9.1, 3.35))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.02, 1.65], wspace=.26,
                            left=.025, right=.985, bottom=.25, top=.85)
    circle, sphere, curves = [fig.add_subplot(grid[0, i]) for i in range(3)]
    draw_circle(circle, deg, representatives)
    draw_sphere(sphere, deg)
    panel_title(circle, "A    Circle slice")
    panel_title(sphere, "B    Unit sphere")
    panel_title(curves, "C    Readout trajectories")
    c, v = vector_pair(deg)
    ts = np.linspace(0, 4., 601)
    curves.axhline(c @ v, color="#647480", lw=.9, ls=(0, (3, 3)))
    curves.text(2.27, .535, r"$f(\infty)=b$", fontsize=7.5, ha="right", color="#465567")
    for p, angle in enumerate(representatives):
        h = unit_plane(np.deg2rad(angle))
        A, B = slopes(h, deg)
        assert label_phase(A, B) == p
        shifted = h + ts[:, None] * v
        scores = shifted @ c / np.linalg.norm(shifted, axis=1)
        curves.plot(ts, scores, lw=2.2, color=COLORS[p])
        if p in (1, 2):
            t_star = -A / B
            shifted = h + t_star * v
            curves.scatter(t_star, (shifted @ c) / np.linalg.norm(shifted), s=22, color="white",
                           edgecolors=COLORS[p], lw=1.35, zorder=3)
    curves.set(xlim=(0, 4), ylim=(-1.13, 1.14), xlabel=r"Relative strength  $t=\alpha/\|h\|$",
               ylabel=r"Score  $f(t)$", yticks=[-1, -.5, 0, .5, 1])
    curves.grid(axis="y", alpha=.14)
    handles = [Line2D([], [], color=cl, lw=3, label=lab) for cl, lab in zip(COLORS, LABELS)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .03),
               columnspacing=2.2)
    finish_figure(fig, output, "figure1_four_phases")


def probability_figure(rows, output, n):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 3.5))
    fig.subplots_adjust(wspace=.38, top=.88, bottom=.17)
    ds = np.arange(2, 129)
    colors = ("#7C588E", "#246D79", "#AD5D20")
    for deg, color in zip((30, 60, 75), colors):
        probs = np.array([exact_negative(d, deg) for d in ds])
        left.plot(ds, np.log10(probs), color=color, label=f"{deg}°", lw=1.8)
    left.set(xlabel=r"Ambient dimension  $d$", ylabel=r"$\log_{10}\,P(f'(0)<0)$", xlim=(2, 128))
    left.legend(title=r"$\theta$", frameon=False, handlelength=1.7)
    panel_title(left, "A    Isotropic prediction")
    deg = 60
    selected = [r for r in rows if r["phase"] == "negative_initial" and r["theta_deg"] == deg]
    xs = np.arange(len(selected))
    expected = [r["theoretical"] for r in selected]
    right.set_yscale("log")
    # The displayed validation window resolves observations; tiny theoretical masses live in panel A.
    floor = min(.5 / n, min(expected[:2]) / 8)
    for x, row in zip(xs, selected):
        if row["theoretical"] >= floor:
            right.scatter(x + .09, row["theoretical"], marker="x", s=38, color="#222F3B", zorder=3)
        if row["hits"]:
            y = row["observed"]
            lo, hi = row["ci95_low"], row["ci95_high"]
            right.errorbar(x - .09, y, yerr=[[y - lo], [hi - y]], fmt="o", color=colors[1],
                           ms=4.5, capsize=3, lw=1)
        else:
            y = row["ci95_high"]
            right.scatter(x - .09, y, marker="v", facecolors="white", edgecolors=colors[1], s=39)
    right.set(xlabel=r"Ambient dimension  $d$", ylabel=r"$P(f'(0)<0)$", xticks=xs,
              xticklabels=[r["dimension"] for r in selected], xlim=(-.45, len(xs) - .5),
              ylim=(floor, 1.05))
    handles = [Line2D([], [], marker="x", color="#222F3B", lw=0, label="Exact (in range)"),
               Line2D([], [], marker="o", color=colors[1], lw=0, label="MC + 95% CI"),
               Line2D([], [], marker="v", markerfacecolor="white", color=colors[1], lw=0, label="Zero hits: 95% upper end")]
    right.legend(handles=handles, frameon=False, loc="upper right", fontsize=7)
    panel_title(right, "B    Monte Carlo at 60°")
    for ax in (left, right):
        ax.grid(axis="y", alpha=.18)
    finish_figure(fig, output, "figure2_isotropic_prevalence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=200000, help="directions per dimension")
    parser.add_argument("--seed", type=int, default=843917)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.samples < 2 or args.batch < 1:
        parser.error("samples must be >=2 and batch positive")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = simulate(args.samples, args.seed, args.batch)
    write_csv(args.output / "phase_volumes.csv", rows)
    conditional = conditional_simulation(args.samples, args.seed + 2)
    write_csv(args.output / "rare_event_validation.csv", conditional)
    checks = derivative_check(args.seed + 1)
    for theta in ANGLES:
        assert abs(exact_negative(2, theta) - theta / 180) < 1e-14
        probs = [exact_negative(d, theta) for d in DIMS]
        assert all(x > y for x, y in zip(probs, probs[1:]))
    ps = [r["exact_binomial_p"] for r in rows]
    checks.update({"n_per_dimension": args.samples, "seed": args.seed, "batch": args.batch,
                   "dimensions": list(DIMS), "angles_degrees": list(ANGLES),
                   "conditional_comparisons": len(conditional),
                   "min_conditional_exact_binomial_p": min(r["exact_binomial_p"] for r in conditional),
                   "conditional_seed": args.seed + 2,
                   "min_exact_binomial_p": min(ps), "comparisons": len(ps),
                   "checks_below_bonferroni_0.05": sum(bool(p < .05 / len(ps)) for p in ps),
                   "python": platform.python_version(), "numpy": np.__version__,
                   "scipy": scipy.__version__, "matplotlib": matplotlib.__version__})
    (args.output / "verification.json").write_text(json.dumps(checks, indent=2) + "\n")
    set_style()
    phase_figure(args.output)
    probability_figure(rows, args.output, args.samples)
    print(json.dumps(checks, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
