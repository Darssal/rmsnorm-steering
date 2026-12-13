"""Independent checks for the technical appendix. Run with Python 3, NumPy, SciPy and SymPy."""
import math
import platform

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import quad

RNG = np.random.default_rng(20261130)


def symbolic_checks():
    a, b, u, q, t = sp.symbols("a b u q t", real=True)
    den = q + 2 * u * t + t**2
    f = (a + b * t) / sp.sqrt(den)
    offset, slope = b * q - a * u, b * u - a
    assert sp.simplify(sp.diff(f, t) * den**sp.Rational(3, 2) - offset - slope * t) == 0
    t_ext = -offset / slope
    square_peak = b**2 + (a - b * u)**2 / (q - u**2)
    assert sp.factor((f**2).subs(t, t_ext) - square_peak) == 0
    cross_poly = q * (a + b * t)**2 - a**2 * den
    assert sp.expand(cross_poly - t * (2 * a * offset + t * (q * b**2 - a**2))) == 0


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def fraction_negative(dim, b, eta):
    cutoff = b * (1 + 2 * eta)
    if cutoff >= 1:
        return 0.0
    omega = math.acos(cutoff)
    if dim == 2:
        return omega / math.pi

    def integrand(z):
        excess = max(0.0, (math.cos(z) - cutoff) / (b + math.cos(z)))
        return excess ** ((dim - 2) / 2)

    value, _ = quad(integrand, 0, omega, epsabs=1e-14, epsrel=1e-12)
    return value / math.pi


def norm_implementation_check():
    dim = 12
    h, w, gamma = RNG.normal(size=(3, dim))
    v = unit(RNG.normal(size=dim))
    c = unit(w * gamma)
    r = np.linalg.norm(h)
    x = h / r
    a, b, u = c @ x, c @ v, v @ x
    epsilon = 0.07
    q = 1 + dim * epsilon / r**2
    doses = np.array([0.0, 0.015, 0.1, 0.4, 1.3, 4.0, 30.0])
    max_error = 0.0
    for t in doses:
        z = h + t * r * v
        actual = w @ (gamma * z / np.sqrt(np.mean(z**2) + epsilon))
        actual /= np.sqrt(dim) * np.linalg.norm(w * gamma)
        predicted = (a + b * t) / np.sqrt(q + 2 * u * t + t**2)
        max_error = max(max_error, abs(actual - predicted))
    assert max_error < 1e-13
    return max_error


def boundaries_and_extrema():
    v = np.array([1.0, 0.0])
    b = 0.5
    c = np.array([b, np.sqrt(1 - b**2)])
    for eta in [0.0, 0.04, (1 - b) / (2 * b), 0.7]:
        q = 1 + eta
        for sign in [-1, 1]:
            x = sign * unit(c + v)
            a, u = x @ c, x @ v
            assert np.isclose(a * u, (1 + b) / 2)
            threshold = (1-b) / (2*b)
            if eta < threshold:
                assert b * q - a * u < 0
            if eta > threshold:
                assert b * q - a * u > 0
            if eta == threshold:
                assert abs(b*q - a*u) < 1e-14
                assert np.sign(b*u-a) == -sign
            x = sign * unit(c - b * v)
            a, u = x @ c, x @ v
            assert b*q - a*u > 0 and np.sign(b*u-a) == -sign
        for x in [v, -v]:
            a, u = x @ c, x @ v
            assert b * u == a and np.isclose(b*q-a*u, b*eta)
    assert fraction_negative(2, np.cos(np.deg2rad(1.0)), 1e-4) == 0.0

    measured_turns = measured_crossings = 0
    for x in unit(RNG.normal(size=(1500, 2))):
        u, a = v @ x, c @ x
        q = 1.02
        offset, slope = b * q - a * u, b * u - a
        if offset * slope >= 0:
            continue
        t = -offset / slope

        def score(t):
            z = x + t * v
            return c @ z / np.sqrt(z @ z + q - 1)

        expected = np.sign(-slope) * np.sqrt(b**2 + slope**2 / (q - u**2))
        assert abs(score(t) - expected) < 3e-13
        before, after = score(0.995 * t), score(1.005 * t)
        assert np.sign(score(t)-before) == np.sign(-slope)
        assert np.sign(score(t)-after) == np.sign(-slope)
        measured_turns += 1
        if (offset < 0 and slope > 0) or (offset > 0 and slope < 0 and a > b * np.sqrt(q)):
            t_cross = 2 * a * offset / (a**2 - q*b**2)
            assert t_cross > t and abs(score(t_cross) - score(0)) < 1e-12
            measured_crossings += 1
    return measured_turns, measured_crossings


def occupancy_check(dim, eta, n=90000):
    b = 0.5
    x = unit(RNG.normal(size=(n, dim)))
    a = b * x[:, 0] + np.sqrt(1 - b**2) * x[:, 1]
    u = x[:, 0]
    offset, slope = b * (1+eta) - a*u, b*u-a
    counts = np.array([np.sum((offset < 0) & (slope < 0)), np.sum((offset < 0) & (slope > 0)),
                       np.sum((offset > 0) & (slope < 0)), np.sum((offset > 0) & (slope > 0))])
    assert counts.sum() == n
    neg = fraction_negative(dim, b, eta)
    prob = np.array([neg, neg, 1-neg, 1-neg]) / 2
    sampling_sd = np.sqrt(n * prob * (1 - prob))
    assert np.all(np.abs(counts - n * prob) < 6 * sampling_sd + 1)
    return neg, counts.tolist()


def probe_cap_check():
    # In two dimensions enumerate the angular cap directly, plus 501 doses.
    delta = np.deg2rad(6)
    v = np.array([1.0, 0.0])
    phi = np.linspace(-delta, delta, 301) + np.deg2rad(50)
    c = np.array([np.cos(np.deg2rad(50)), np.sin(np.deg2rad(50))])
    readouts = np.column_stack([np.cos(phi), np.sin(phi)])
    q, t_max = 1.04, 2.5
    yes = no = 0
    for angle in np.linspace(-np.pi, np.pi, 101):
        x = np.array([np.cos(angle), np.sin(angle)])
        u = v @ x
        k0, k1 = q*v-u*x, u*v-x
        ends = np.array([k0, k0 + t_max*k1])
        certificate = np.all(ends @ c < -np.linalg.norm(ends, axis=1) * np.sin(delta))
        doses = np.linspace(0, t_max, 501)
        z = x[None, :] + doses[:, None] * v
        squared_scale = np.sum(z*z, axis=1) + q-1
        jacobian_v = v / np.sqrt(squared_scale[:,None]) - z * (z @ v / squared_scale**1.5)[:,None]
        grid_max = (jacobian_v @ readouts.T).max()
        assert certificate == (grid_max < 0.0)
        yes += int(certificate)
        no += int(not certificate)
    assert yes and no
    return yes, no


def main():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, SymPy {sp.__version__}")
    symbolic_checks()
    print("Symbolic derivative, extremal value, baseline-return polynomial: verified")
    print("Max error against direct RMSNorm implementation:", norm_implementation_check())
    print("Directly verified internal extrema and baseline crossings:", boundaries_and_extrema())
    for dim, eta in [(2, 0.0), (2, 0.2), (3, 0.0), (8, 0.05), (32, 0.0), (3, 0.6)]:
        neg, counts = occupancy_check(dim, eta)
        print(f"Sphere d={dim:2}, eta={eta:.2f}, p(initial negative)={neg:.9g}, 90000 draw counts={counts}")
    print("Cap certificates agreeing with exhaustive two-dimensional grids, pass/fail:", probe_cap_check())


if __name__ == "__main__":
    main()
