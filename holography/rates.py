"""Analytic lower bounds on negative log fidelity, in nats per copy.

The real and conjugate examples use the same controlled-Pauli isometry.
No optimizer is needed. A suboptimal strictly positive rate suffices.
"""
from math import atan, cos, exp, log, pi, sin, sqrt

import numpy as np

from modular import AB, BC, choi, reduced, step


def omega(ratio):
    """Harmonic measure of a radial slit at zero in a unit disk."""
    if not 0 < ratio < 1:
        raise ValueError("the slit must start inside the disk")
    return 1-4*atan(sqrt(ratio))/pi


def polarization(sign, t):
    """Coefficient of Z_A X_B in the reduced density matrix on AB."""
    if sign == 0:
        x = sqrt(.5)
        return x*cos(t*log((1+x)/(1-x)))
    theta = log(5)*t
    return (2*cos(theta)+sign*sin(theta))/3


def renyi(r, order):
    """Four probabilities (1+r)/4, (1-r)/4, both repeated twice."""
    p = (1+r)/2
    if order == 1:
        return log(2)-p*log(p)-(1-p)*log(1-p)
    return log(2)+log(p**order+(1-p)**order)/(1-order)


def exponents():
    """Use inequalities on complete intervals. Grids are only cross-checks."""
    lo, hi = .24, .48
    tau = .25
    # r_+ is concave and positive on this interval. r_- is decreasing
    # and positive. Entropy decreases as r increases in [0, 1].
    r_plus_min = min(polarization(1, t) for t in (lo, hi))
    r_minus_max = polarization(-1, lo)
    gap = renyi(r_minus_max, 1/(1-tau))-renyi(r_plus_min, 1/(1+tau))
    # Multiply f(t)f(-t) and use the disk in the variable t^2.
    pair = omega((lo/hi)**2)*tau*gap
    # For a reference with two flat cuts the same product cancels its rank.
    flat = pair/2
    # In the real example r decreases, S increases. Use [.06,.12] and [.24,.48].
    u = .05
    gap_real = (renyi(polarization(0, .24), 1/(1-u))
                - renyi(polarization(0, .12), 1/(1+u)))
    real = omega(.5)*u*gap_real/2
    return gap, pair, flat, gap_real, real


def strip_amplitude(v, w, z):
    """Analytic continuation of <T_Y(t)v|T_Y(t)w> from real t.

    Use the positive Schmidt values of each state. At the top and bottom
    of the strip the exponents have real parts 0 or 2.
    """
    mats = []
    for state, time in [(v, z.conjugate()), (w, z)]:
        x = state.transpose(1, 2, 0, 3).reshape(4, -1)
        left, roots, right = np.linalg.svd(x, full_matrices=False)
        active = roots > 0
        vals = np.zeros_like(roots, dtype=complex)
        vals[active] = np.exp((1+2j*time)*np.log(roots[active]))
        mats.append((left*vals) @ right)
    return np.vdot(*mats)


def verify():
    plus, minus = choi(1), choi(-1)
    gap, pair, flat, gap_real, real = exponents()
    if min(gap, gap_real) <= 0 or not (pair > .0077 and flat > .00385 and real > .00010):
        raise AssertionError("exponent outside the stated bounds")
    for sign in (-1, 0, 1):
        v = choi(sign)
        for t in np.linspace(-.48, .48, 65):
            r = polarization(sign, t)
            actual = np.linalg.eigvalsh(reduced(step(v, BC, t), AB))
            expected = np.sort(np.array([1-r, 1-r, 1+r, 1+r])/4)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-15)
            if t >= .24:
                sampled = renyi(polarization(-1, t), 4/3)-renyi(polarization(1, t), .8)
                if sampled < gap-1e-14:
                    raise AssertionError("sampled gap violates analytic lower bound")
    # Smoke tests for the bounded-strip argument, including rank-one cuts.
    rng = np.random.default_rng(701)
    product = np.zeros_like(plus)
    product[0, 0, 0, 0] = 1
    for w in [minus, product]+[rng.normal(size=plus.shape)
                               +1j*rng.normal(size=plus.shape) for _ in range(8)]:
        w = w/np.linalg.norm(w)
        for t in (-2., -.24, 0., .48, 2.):
            np.testing.assert_allclose(strip_amplitude(plus, w, t),
                                       np.vdot(step(plus, BC, t), step(w, BC, t)),
                                       rtol=0, atol=4e-15)
            for y in (-.5, -.37, .38, .5):
                if abs(strip_amplitude(plus, w, t+1j*y)) > 1+2e-14:
                    raise AssertionError("strip bound failed")
    rows = []
    for k in range(14):
        n = 2**k
        # The identity is a feasible local unitary. The squared overlap
        # cannot exceed the theorem bound. Small exponentials may underflow.
        ach = abs(np.vdot(plus, minus))**(2*n)
        if ach > exp(-pair*n)+1e-14:
            raise AssertionError("identity exceeds claimed upper bound")
        rows.append([n, n*pair, n*flat, n*real, exp(-pair*n),
                     exp(-flat*n), exp(-real*n)])
    return rows
