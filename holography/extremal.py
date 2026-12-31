"""Spacelike geodesics in evolving Einstein--scalar patches.

Solve a boundary-value problem by spectral integration on a half arc.
This tests the short-interval extremal branch. It does not search global
spacetime for competing surfaces. All lengths use natural logarithms.
"""
from functools import lru_cache
from math import cosh, log, sinh, sqrt, tanh

import numpy as np
from numpy.polynomial import legendre as leg

import bulk
import evolve


def abel_initial(z, kappa, v, mass):
    """Abel metric for a=1, b=2. Expand U in z^2 to avoid 1-H/U^3 loss."""
    if z[-1] > .275 or mass != 2.5:
        raise ValueError("series restricted to z <= .275, mass=2.5")
    n = np.arange(151, dtype=float)
    c = np.ones_like(n)
    c[1:] = np.cumprod((2*n[1:]-1)/(2*n[1:]))
    # F(x) = [3+(1-8x)^(-1/2)]/[4(1-9x)], U_n = c_n F_n.
    f = ((3*9.**n+np.convolve(9.**n, c*8.**n)[:len(n)])/4)
    g = f*c
    cube = np.convolve(np.convolve(g, g), g)[:len(n)]
    top = cube-(1+2*n)*g
    np.testing.assert_allclose(top[:3], [0., 0., 3.], atol=1e-12)
    G = np.polynomial.polynomial.polyval(z*z, g)
    q2 = np.polynomial.polynomial.polyval(z*z, top[2:])/G
    state = np.zeros((len(z), 2, 2))
    state[:, 0, 0] = np.sqrt(q2)
    return state, 1/G**2


def patch(steps, max_time, margin, kappa=0., mass=evolve.M, v=evolve.V,
          initializer=evolve.initial):
    snapshots = []
    _, initial_error, momentum_error = evolve.integrate(
        steps, kappa, v, mass, max_time, margin,
        snapshots=snapshots, initializer=initializer)
    dt = max_time/steps
    return np.asarray(snapshots), dt, dt/evolve.COURANT, max(initial_error, momentum_error)


def weights(x, count):
    """Six interpolation nodes and Lagrange weights for value and derivative."""
    if np.any(x < -1e-10) or np.any(x > count-1+1e-10):
        raise ValueError("geodesic left the evolved patch")
    base = np.clip(np.floor(x).astype(int)-2, 0, count-6)
    nodes = base[:, None]+np.arange(6)
    offset = x[:, None]-base[:, None]
    w = np.ones_like(nodes, dtype=float)
    dw = np.zeros_like(w)
    for i in range(6):
        diff = np.arange(6)-i
        denom = np.where(diff == 0, 1, diff)
        factor = np.where(diff == 0, 1., (offset-i)/denom)
        dw = dw*factor+w*np.where(diff == 0, 0., 1./denom)
        w *= factor
    return nodes, w, dw


def metric(grid, time, z):
    data, dt, dz, _ = grid
    it, wt, derivative = weights(time/dt, data.shape[0])
    iz, wz, _ = weights(z/dz, data.shape[1])
    blocks = data[it[:, :, None], iz[:, None, :]]
    radial = np.einsum('nizd,nz->nid', blocks, wz)
    m, delta = np.einsum('nid,ni->dn', radial, wt)
    # Subtract a constant to condition the time derivative.
    mt, dt_delta = np.einsum('nid,ni->dn', radial-radial[:, 0:1, :], derivative)/dt
    F = 1-z*z*m
    A = F*np.exp(-2*delta)
    Ft = -z*z*mt
    At = np.exp(-2*delta)*(Ft-2*F*dt_delta)
    return m, F, A, Ft, At, delta


@lru_cache(maxsize=6)
def integration(nodes):
    """Gauss nodes on [0,pi/2] and partial quadrature to every node."""
    u, w = leg.leggauss(nodes)
    basis = leg.legvander(u, nodes)
    antider = np.empty((nodes, nodes))
    antider[:, 0] = u+1
    for k in range(1, nodes):
        antider[:, k] = (basis[:, k+1]-basis[:, k-1])/(2*k+1)
    inverse = ((np.arange(nodes)+.5)[:, None]*basis[:, :nodes].T)*w
    theta = np.pi*(1+u)/4
    return theta, w*np.pi/4, (antider @ inverse)*np.pi/4


def arc(grid, ell, time=0., chi=0., nodes=32):
    """Reflection in x for chi=0, or in (x,T) for time=0.

    w is the central turning radius, B=A*dT/dx, z=w*cos(theta).
    Use a fixed-point solve in w, B(0), B(theta) and T(theta).
    """
    if time*chi != 0 or chi < 0:
        raise ValueError("only the two indicated reflection symmetries")
    theta, weights_all, accumulate = integration(nodes)
    cosine, tan2 = np.cos(theta), np.tan(theta)**2
    width = ell*cosh(chi)
    speed = tanh(chi)
    t = time+np.sin(theta)*(ell*sinh(chi)/2)
    w = ell/2
    extra = np.zeros_like(t)
    B0 = speed
    for iteration in range(40):
        z = w*cosine
        m, F, A, Ft, At, delta = metric(grid, t, z)
        center = metric(grid, np.array([0. if chi else t[0]]), np.array([w]))
        m0, A0, delta0 = center[0][0], center[2][0], center[5][0]
        B = B0+extra
        base = B0*B0/A0
        nu = 1-base
        # Subtract B^2/A - B0^2/A0 before division by tan^2 at the turn.
        A_difference = np.exp(-2*delta0)*(z*z*m-w*w*m0-F*np.expm1(-2*(delta-delta0)))
        correction = (extra*(B+B0)+base*A_difference)/(A*nu*tan2)
        if nu <= 0 or np.min(1+correction) <= 0:
            raise ArithmeticError("non-spacelike trial arc")
        den = np.sqrt(F*(1+correction))
        # H=1/den. Evaluate H-1 with explicit vacuum subtraction.
        Hm1 = (z*z*m-F*correction)/(den*(1+den))
        dx = w*cosine/(sqrt(nu)*den)
        dT = B/A*dx
        dB = .5*dx*(Ft/F*nu*tan2*(1+correction)+At*(B/A)**2)
        midpoint_T = 0. if chi else time-weights_all@dT
        t_new = midpoint_T+accumulate@dT
        half_width = weights_all@dx
        w_new = w*width/(2*half_width)
        B0_new = B0+speed-(weights_all@dT)/half_width if chi else 0.
        extra_new = accumulate@dB
        error = max(abs(B0_new-B0), abs(w_new-w)/w, np.max(np.abs(t_new-t)),
                    np.max(np.abs(extra_new-extra)))
        if error < 1.5e-14:
            length = 2*log(2*w)+2*weights_all@(Hm1/cosine)
            return length, iteration+1, error
        t, w, B0, extra = t_new, w_new, B0_new, extra_new
    raise ArithmeticError("short arc did not converge")


def time_check(steps=80, nodes=32, time=.1):
    ref = patch(steps, .105, .18, 0.)
    alt = patch(steps, .105, .18, evolve.KAPPA)
    rows = []
    for ell in (.16, .12, .08, .06, .04):
        one = arc(ref, ell, time=time, nodes=nodes)
        two = arc(alt, ell, time=time, nodes=nodes)
        diff = two[0]-one[0]
        ratio = diff/(-evolve.V**2*evolve.KAPPA**2*time**4*ell**4/90)
        rows.append([steps, nodes, time, ell, one[0], two[0], diff, ratio,
                     max(one[1], two[1]), max(one[2], two[2])])
    return rows


def tilt_check(steps=64, nodes=32, chi=log(2)):
    grid = patch(steps, .02, .07, mass=2.5, initializer=abel_initial)
    rows = []
    for ell in (.048, .04, .032, .024, .016):
        opp = .5*sum(log(sinh(a*u)/a) for a in (1, 2)
                     for u in (ell*np.exp(chi), ell*np.exp(-chi)))
        length, its, err = arc(grid, ell, chi=chi, nodes=nodes)
        same = arc(grid, ell, nodes=nodes)[0]
        diff = opp-length
        ratio = diff/(-ell**4*(cosh(4*chi)-1)/40)
        control = same-log(sinh(ell)*sinh(2*ell)/2)
        rows.append([steps, nodes, ell, opp, length, diff, ratio, abs(control),
                     grid[-1], its, err])
    return rows


def controls():
    """Tilted vacuum and static black hole give exact independent controls."""
    for mass in (0., .1, 2.5):
        grid = patch(32, .02, .07, v=0., mass=mass)
        for ell in (.02, .048):
            measured = arc(grid, ell, chi=log(2))[0]
            known = sum(log(sinh(t*sqrt(mass))/sqrt(mass) if mass else t)
                        for t in (2*ell, ell/2))
            np.testing.assert_allclose(measured, known, atol=1e-12, rtol=0)
    z = np.linspace(.01, .27, 50)
    state, F = abel_initial(z, 0., 0., 2.5)
    G, _, energy = bulk.geometry(z)
    np.testing.assert_allclose(F, 1/G**2, atol=2e-14, rtol=0)
    np.testing.assert_allclose(F*z**4*state[:, 0, 0]**2, energy,
                               atol=2e-14, rtol=0)


def scan():
    """Vary mesh size and integration order separately and together."""
    controls()
    tilted, later = [], []
    for steps, nodes in ((24, 20), (48, 20), (48, 32), (96, 32), (96, 52)):
        tilted.extend(tilt_check(steps, nodes))
        later.extend(time_check(steps, nodes))
    rt, rl = np.array(tilted), np.array(later)
    if (np.max(rt[:, 7]) > 5e-12 or np.max(rt[:, 8]) > 1e-8
            or np.max(np.abs(rt[:, 6]-1)) > .006
            or np.max(np.abs(rl[:, 7]-1)) > .009):
        raise AssertionError("extremal curve outside control tolerances")
    if np.max(np.ptp(rt[:, 6].reshape(-1, 5), axis=0)) > 1e-5:
        raise AssertionError("tilt difference did not converge")
    if np.max(np.ptp(rl[:, 7].reshape(-1, 5), axis=0)) > .001:
        raise AssertionError("time difference did not converge")
    return tilted, later
