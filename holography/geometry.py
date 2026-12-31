"""Equal-time inversion and the signed consistency test.

All entropies use natural logarithms. c is the central charge of ONE
chirality, c_L = c_R = c. Matrices have endpoint order p, x_1,...,x_m,q,r.
There is no gravitational assumption in the algebraic reconstruction.
"""
from __future__ import annotations

import numpy as np


def from_coordinates(left, right, weights=None):
    """Return log D_ij in a finite projective chart, and the signed j vector.

    log D_ij = 6 S_ij/c. Independent endpoint conventions enter additively.
    The anchors are the first and last two entries of each coordinate array.
    """
    left, right = (np.asarray(x, dtype=float) for x in (left, right))
    if left.shape != right.shape or left.ndim != 1 or left.size < 4:
        raise ValueError("need matching coordinate vectors with >=4 entries")
    if weights is None:
        weights = np.zeros_like(left)
    log_d = np.add.outer(weights, weights)
    coords = []
    for f in (left, right):
        if not np.all(np.isfinite(f)) or not np.all(np.diff(f) > 0):
            raise ValueError("one increasing branch required")
        dist = np.abs(f[:, None] - f[None, :])
        np.fill_diagonal(dist, 1.0)
        log_d = log_d + np.log(dist)
        p, q, r = f[0], f[-2], f[-1]
        x = f[1:-2]
        coords.append((x - p) * (r - q) / ((q - p) * (r - x)))
    np.fill_diagonal(log_d, -np.inf)
    return log_d, coords[0] - coords[1], np.array(coords)


def ratios(log_d):
    """Compute P, Q and the pairwise products of coordinate differences."""
    d = np.asarray(log_d, dtype=float)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or len(d) < 4:
        raise ValueError("need a square table with at least four endpoints")
    mask = ~np.eye(len(d), dtype=bool)
    if not np.all(np.isfinite(d[mask])) or not np.allclose(d, d.T):
        raise ValueError("expected a symmetric table, finite off the diagonal")
    x = slice(1, -2)
    p = np.exp(d[0, x] + d[-2, -1] - d[0, -2] - d[x, -1])
    q = np.exp(d[x, -2] + d[0, -1] - d[0, -2] - d[x, -1])
    xy = d[x, x].copy()
    np.fill_diagonal(xy, -np.inf)
    b = np.exp(xy + d[0, -1] + d[-2, -1] - d[0, -2]
               - np.add.outer(d[x, -1], d[x, -1]))
    return p, q, b


def gram(log_d):
    """Return the two-root sum s, and G which must factor as j j^T."""
    p, q, b = ratios(log_d)
    s = 1 + p - q
    g = s*s - 4*p
    G = (np.add.outer(g, g) - np.subtract.outer(s, s)**2 + 4*b) / 2
    return s, G


def invert(log_d, sign=None, tol=1e-10):
    """Check finite-data consistency and return the two normalized charts.

    The optional sign is that of j at the anchor with largest G_xx.
    It is one bit, not the full measured response vector. The validation
    tolerance is absolute; this function does not fit noisy data.
    """
    s, G = gram(log_d)
    i = int(np.argmax(np.diag(G)))
    if G[i, i] > tol:
        d = G[:, i] / np.sqrt(G[i, i])
        if sign is not None:
            if sign not in (-1, 1):
                raise ValueError("expected a nonzero orientation sign")
            d *= sign
    else:
        d = np.zeros_like(s)
    if np.max(np.abs(G - np.outer(d, d))) > tol:
        raise ValueError("rank-one positive semidefinite test failed")
    charts = np.stack(((s+d)/2, (s-d)/2))
    if (np.any(charts <= 0) or np.any(charts >= 1)
            or np.any(np.diff(charts, axis=1) <= 0)):
        raise ValueError("reconstructed coordinates violate interval order")
    return charts


def residual(log_d, j):
    """Joint residual. Unlike the sign-only inversion this tests all J's."""
    s, G = gram(log_d)
    j = np.asarray(j, dtype=float)
    if j.shape != s.shape or not np.all(np.isfinite(j)):
        raise ValueError("one finite oriented response per interior endpoint")
    return G - np.outer(j, j)


def diagonal(p, q, j):
    """Single-quadrilateral residual in the same convention as gram()."""
    return (1 + p - q)**2 - 4*p - j*j


def thermal_ratio(beta, spacing=1.0):
    """Equal spacing in the infinite-line chiral thermal state."""
    return 0.25 / np.cosh(np.pi * spacing / beta)**2


def sector_test():
    """Aligned and counter-propagating copies; only j changes with fraction."""
    u, v = thermal_ratio(4), thermal_ratio(2)
    p, q = u*v, (1-u)*(1-v)
    rows = []
    for frac in np.arange(17)/16:
        j = (2*frac-1)*(u-v)
        value = diagonal(p, q, j)
        np.testing.assert_allclose(value, 4*frac*(1-frac)*(u-v)**2, atol=2e-15)
        rows.append([frac, p, q, j, value])
    return rows


def self_test():
    """Stress-test scale cancellation, uniqueness, converse and null cases."""
    rng = np.random.default_rng(7319)
    worst = 0.0
    for trial in range(100):
        n = 14
        # Nonuniform point sets and arbitrary finite endpoint counterterms.
        f = np.cumsum(rng.uniform(0.3, 2, (2, n)), axis=1)
        f[:, -1] += 4
        d, j, truth = from_coordinates(f[0], f[1], rng.uniform(-6, 6, n))
        s, G = gram(d)
        i = int(np.argmax(np.diag(G)))
        reconstructed = invert(d, np.sign(j[i]))
        err = np.max(np.abs(reconstructed-truth))
        worst = max(worst, err)
        np.testing.assert_allclose(reconstructed, truth, atol=1e-11, rtol=0)
        np.testing.assert_allclose(residual(d, j), 0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(invert(d, -np.sign(j[i])), truth[::-1],
                                   atol=1e-11, rtol=0)
        # Interior-pair corruption: every single-anchor diagonal is unchanged.
        altered = d.copy()
        altered[1, 3] += 0.1
        altered[3, 1] = altered[1, 3]
        np.testing.assert_allclose(np.diag(gram(altered)[1]), np.diag(G))
        try:
            invert(altered)
        except ValueError:
            pass
        else:
            raise AssertionError("a corrupted table passed")
    f = np.arange(9, dtype=float)
    d, j, expected = from_coordinates(f, f)
    np.testing.assert_allclose(invert(d), expected, atol=2e-14)
    # Valid increasing charts whose ordering changes at an interior point.
    f = np.array([0, 0.2, 0.5, 0.7, 1, 2])
    g = np.array([0, 0.3, 0.5, 0.6, 1, 2])
    d, j, expected = from_coordinates(f, g)
    G = gram(d)[1]
    np.testing.assert_allclose(invert(d, np.sign(j[np.argmax(G.diagonal())])),
                               expected, atol=2e-14)
    if not np.any(G < -1e-4):
        raise AssertionError("test must include sign changes")
    return worst
