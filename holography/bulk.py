"""Forward checks on a connected Einstein-scalar initial slice.

Units are L_AdS = a = 1 and b = 2. z is the inverse area radius,
not the Fefferman-Graham radial variable. Only the right exterior is used.
The time-dependent HRT coefficient in the note is an analytic prediction.
"""
from functools import lru_cache
from math import log, sinh, tanh

import numpy as np


@lru_cache(maxsize=16)
def rule(nodes):
    q, w = np.polynomial.legendre.leggauss(nodes)
    return np.sin(np.pi*(1+q)/4), w/2  # arcsine average in sin^2(theta)


def geometry(z, nodes=96):
    """Return G(z^2), m and 1+K via the pole-subtracted Abel formula."""
    z = np.asarray(z)
    if np.any(z <= 0) or np.any(z >= 1/3):
        raise ValueError("expected 0 < z < 1/3")
    s, w = rule(nodes)
    lam = 8*s*s
    weights = w*lam/(4*(9-lam))
    f = (1-9*z*z)**(-.5)
    r = (1 - (z*z)[..., None]*lam)**(-.5)
    G = 1.5*f - r @ weights
    # H = G + 2 z^2 dG/d(z^2). The dimensionless curvature is -H/G^3.
    H = 1.5*f**3 - (r**3) @ weights
    mass = (1-1/G**2)/(z*z)
    return G, mass, 1-H/G**3


def raw_abel(z, nodes=256):
    """Use the derivative of the boundary inverse width, without pole subtraction."""
    s, w = rule(nodes)
    u = ((np.asarray(z)[..., None])*s)**2
    return ((3 + 1/np.sqrt(1-8*u))/(4*(1-9*u))) @ w


def geodesic(zstar, nodes=96):
    """Width and renormalized length by *forward* radial quadratures."""
    s, w = rule(nodes)
    G = geometry(zstar*s, nodes)[0]
    width = np.pi*zstar*(w @ (s*G))
    length = 2*log(2*zstar) + np.pi*(w @ ((G-1)/s))
    return width, length


def test_inverse():
    """Compare width, length, curvature and small-z asymptotics independently."""
    z = np.linspace(.002, .332, 301)
    G, mass, energy = geometry(z)
    if not (np.all((0 < energy) & (energy < 1)) and np.all(np.diff(mass) < 0)):
        raise AssertionError("exterior inequalities violated")
    np.testing.assert_allclose(G, raw_abel(z), rtol=4e-13, atol=1e-13)
    # K+1 = -z^3 m'(z)/2, independently differencing m in the interior.
    zc = np.linspace(.015, .32, 30)
    dz = 2e-6
    dm = (geometry(zc+dz)[1]-geometry(zc-dz)[1])/(2*dz)
    np.testing.assert_allclose(-zc**3*dm/2, geometry(zc)[2], atol=2e-9, rtol=1e-7)
    np.testing.assert_allclose(mass[0], 10., atol=2e-5, rtol=0)
    check = .01
    np.testing.assert_allclose(geometry(check)[2]/check**4, 3., rtol=.002)
    rows = []
    for ell in (.05, .1, .2, .4, .8, 1., 1.5, 2., 2.5, 3., 3.5, 4.):
        zstar = 1/(1/tanh(ell)+2/tanh(2*ell))
        expected = log(sinh(ell)*sinh(2*ell)/2)
        width, length = geodesic(zstar, 128)
        width2, length2 = geodesic(zstar, 192)
        change = max(abs(width-width2), abs(length-length2))
        g, m, e = geometry(zstar)
        rows.append([ell, zstar, width, expected, length, abs(width-ell),
                     abs(length-expected), change, g, m, e])
    if max(max(row[5:8]) for row in rows) > 5e-10:
        raise AssertionError("forward geodesic check failed")
    return rows
