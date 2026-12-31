"""Finite modular time on three adjacent blocks of a Gaussian fermion chain.

The environment D is an arbitrary purification. Only ABC is needed.
A correlation-matrix calculation fixes every value at a sampled time.
The coverage bound in cover() controls resolution in time, not roundoff.
"""
from math import cosh, log, pi, sinh, sqrt

import numpy as np

from geometry import thermal_ratio
from lattice import correlation, entropy
from rates import omega


def matrix(h, boosted=False, modes=32768):
    if boosted:
        return correlation(3*h, 4*h, 2*h, modes)
    r = np.arange(3*h)
    return .5*np.sinc((r[:, None]-r[None, :])/2)


def setup(h, boosted=False, floor=1e-12, modes=32768):
    c = matrix(h, boosted, modes)
    q, v = np.linalg.eigh(c[h:, h:])
    w = np.clip(q, floor, 1-floor)
    freq = np.log(w)-np.log1p(-w)
    # The diagonal blocks A and B stay fixed. Only AB cross-correlations move.
    return c[:h, :h], c[h:2*h, h:2*h], c[:h, h:] @ v, freq, v[:h, :].conj().T


def occupation(setup_data, time):
    a, b, l, freq, r = setup_data
    cross = (l*np.exp(-1j*time*freq)) @ r
    return np.linalg.eigvalsh(np.block([[a, cross], [cross.conj().T, b]]))


def renyi(occ, order):
    if order == 1:
        return entropy(occ)
    w = np.clip(occ, 0, 1)
    return np.log(w**order+(1-w)**order).sum()/(1-order)


def prediction(time, boosted, order=1.):
    u, v = (thermal_ratio(4), thermal_ratio(2)) if boosted else (.25, .25)
    ch, sh = cosh(pi*time), sinh(pi*time)
    return (1+1/order)*log((ch+(1-2*u)*sh)*(ch-(1-2*v)*sh))/12


def profile(h, boosted, times, floor=1e-12, modes=32768):
    data = setup(h, boosted, floor, modes)
    occ0 = occupation(data, 0)
    orders = [1., 1/.98, 1/1.02]
    zero = [renyi(occ0, alpha) for alpha in orders]
    rows = []
    for t in times:
        occ = occupation(data, t)
        row = [h, int(boosted), t]
        for alpha, base in zip(orders, zero):
            shift = renyi(occ, alpha)-base
            target = prediction(t, boosted, alpha)
            row += [shift, target, abs(shift-target)]
        rows.append(row)
    return rows


def scan():
    times = np.arange(-8, 9)*.06
    rows = []
    for boosted in (False, True):
        for h in (4, 8, 16, 32, 64, 128, 256):
            selected = times if h <= 64 else times[::4]
            out = profile(h, boosted, selected)
            if h in (8, 64, 256):
                ref = profile(h, boosted, selected, floor=1e-10, modes=65536)
                np.testing.assert_allclose(out, ref, atol=3e-8, rtol=0)
            if h == 256 and np.max(np.asarray(out)[:, [5, 8, 11]]) > 8e-6:
                raise AssertionError("large blocks do not approach the predicted curve")
            if not boosted:
                np.testing.assert_allclose(np.asarray(out)[:, 3:],
                                           np.asarray(out)[::-1, 3:], atol=1e-12)
            rows.extend(out)
    return rows


def cover(h=4, steps=2048, tau=.025, floor=1e-14):
    """Subtract a Lipschitz allowance on two intervals to avoid a grid-only gap.

    Both intervals have equal a/b. This gives a lower bound for the
    regularized four-party negative log stabilizer fidelity, up to numerical
    eigenvalue error. No claim of validated floating-point arithmetic.
    """
    data = setup(h, floor=floor)
    # The largest possible norm of the centered modular generator on the
    # purification is sqrt(2h), using s(1-s) log^2[s/(1-s)] <= 1 per mode.
    lip = (2/tau)*2**(tau*h)*sqrt(2*h)
    lo = (.04, .06)
    hi = (.30, .45)
    low_max = max(renyi(occupation(data, t), 1/(1+tau))
                  for t in np.linspace(*lo, steps+1))
    high_min = min(renyi(occupation(data, t), 1/(1-tau))
                   for t in np.linspace(*hi, steps+1))
    allowance = lip*(lo[1]-lo[0]+hi[1]-hi[0])/(2*steps)
    gap = high_min-low_max-allowance
    rate = omega(2/3)*tau*gap/2
    if gap <= 0:
        raise AssertionError("grid too coarse for a positive gap")
    return [h, steps, tau, low_max, high_min, allowance, gap, rate]


def grid_checks():
    # One-site blocks in the half-filled vacuum permit an exact independent
    # check. The AC correlation vanishes and the BC modular gate is a rotation.
    k = log((.5+1/pi)/(.5-1/pi))
    for t in (.0, .12, .24, .48):
        off = np.cos(k*t)/pi
        np.testing.assert_allclose(occupation(setup(1), t),
                                   [.5-off, .5+off], rtol=0, atol=1e-14)
    rows = [cover(h=h, steps=n) for h in (4, 8) for n in (1024, 2048)]
    for row in rows:
        ref = cover(h=row[0], steps=row[1], floor=1e-11)
        np.testing.assert_allclose(row, ref, atol=1e-7, rtol=0)
    return rows
