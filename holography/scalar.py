"""Independent geodesic integration on a time-symmetric Einstein-scalar slice.

AdS radius is the unit of length. The initial scalar profile is phi = A z^D
in the near-boundary patch used by all six geodesics. The normal derivative
and the extrinsic curvature vanish. This computes the classical length term.
"""
from functools import lru_cache
from math import exp, gamma, log, sinh, sqrt

import numpy as np

from geometry import diagonal


def coefficient(delta):
    nu = 2*delta
    beta = gamma(delta+1)*sqrt(np.pi)/gamma(delta+1.5)
    return (3/128)*beta*(5+3**(nu+1)-2**(nu+3))/2**nu


def series(delta, amplitude, mass, order=9):
    """Frobenius solution of z^2 f'' - z f' + lambda z^(2D) f = 0."""
    if not delta > 1:
        raise ValueError("the stated boundary conditions require D > 1")
    lam = 0.5*delta*(delta-1)*amplitude**2
    terms = []
    for start, value in ((0., 1.), (2., mass)):
        if start != 0:
            terms.append((start, value))
        for k in range(1, order+1):
            power = start + 2*k*delta
            value *= -lam/(power*(power-2))
            terms.append((power, value))
    return terms


@lru_cache(maxsize=32)
def rule(nodes, delta, order):
    # v = z/z_turn = sin(theta) removes the turning-point root.
    x, w = np.polynomial.legendre.leggauss(nodes)
    theta = (x+1)*(np.pi/4)
    v = np.sin(theta)
    c2 = np.cos(theta)**2
    powers = np.array([p for p, _ in series(delta, 1, 1, order)])
    # Evaluate (f(z_turn * v)-f(z_turn))/(1-v^2) without subtracting
    # two nearly equal numbers at the turning point.
    factors = np.expm1(powers[:, None]*np.log(v))/c2
    return v, c2, w*(np.pi/4), powers, factors


def widths_and_lengths(turn, terms, nodes, delta, order):
    v, c2, weights, powers, factors = rule(nodes, delta, order)
    increments = np.array([c for _, c in terms])*turn**powers
    ft = 1 + np.sum(increments)
    gap = increments @ factors
    f = ft + c2*gap
    # sqrt(f(v)^2 - f(1)^2 v^2) / cos(theta).
    den2 = ft*ft + (f+ft)*gap
    if np.min(den2) <= 0 or np.min(f) <= 0:
        raise ValueError("trial turning point leaves the simple branch")
    den = np.sqrt(den2)
    width = 2*turn*(weights @ (ft*v/(f*den)))
    # Subtract the pure-AdS UV pole, with renormalized vacuum length 2 log l.
    length = 2*log(2*turn) + 2*(weights @ ((f/den-1)/v))
    return width, length


def ren_length(width, delta, amplitude, mass, nodes=96, order=9):
    terms = series(delta, amplitude, mass, order)
    lo, hi = 0., width
    if widths_and_lengths(hi, terms, nodes, delta, order)[0] <= width:
        raise ValueError("turning point not bracketed")
    for _ in range(54):
        z = (lo+hi)/2
        w, length = widths_and_lengths(z, terms, nodes, delta, order)
        if w < width:
            lo = z
        else:
            hi = z
    if abs(width-w) > 1e-13:
        raise ArithmeticError("turning point iteration did not converge")
    return length


def defect(spacing, delta, amplitude=.8, mass=.2, nodes=96, order=9):
    a, b, c = [ren_length(i*spacing, delta, amplitude, mass, nodes, order)
               for i in (1, 2, 3)]
    p, q = exp(2*a-2*b), exp(a+c-2*b)
    return diagonal(p, q, 0.)


def self_test():
    """Independent exact vacuum and nonrotating BTZ reference lengths."""
    errors = []
    for mass in (0., .2, .5):
        for ell in (0.01, 0.15, 0.5):
            expected = 2*log(sinh(sqrt(mass)*ell)/sqrt(mass) if mass else ell)
            actual = ren_length(ell, 1.5, 0., mass)
            errors.append(abs(actual-expected))
        errors.append(abs(defect(.12, 1.5, amplitude=0., mass=mass)))
    if max(errors) > 1e-12:
        raise AssertionError("reference geometry test failed")
    np.testing.assert_allclose(coefficient(1.5), 99*np.pi/4096, atol=2e-15)
    return max(errors)


def scan():
    rows = []
    for delta in (1.25, 1.5, 1.75, 2., 2.5):
        last = None
        for ell in (.2, .1, .05, .025, .0125, .00625):
            val = defect(ell, delta)
            if val <= 0:
                raise AssertionError("unresolved small-interval defect")
            controls = [defect(ell, delta, nodes=48),
                        defect(ell, delta, nodes=160, order=12)]
            pred = coefficient(delta)*.8**2*ell**(2*delta)
            # Slope uses (ell, 2*ell). First row in each group has no predecessor.
            slope = log(last/val, 2)/2 if last is not None else None
            rows.append([delta, ell, val, pred, val/pred, slope,
                         max(abs(v-val) for v in controls)])
            last = val
        if abs(rows[-1][4]-1) > .006 or abs(slope-delta) > .006:
            raise AssertionError("near-boundary limit outside error budget")
    return rows
