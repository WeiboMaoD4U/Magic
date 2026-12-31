"""Short-time Einstein--scalar evolution near one AdS3 boundary.

Use the inverse area radius z, zero non-normalizable sources and boundary
proper time. Integrate the radial constraints afresh at every RK stage.
The mesh shrinks so no outer-edge boundary condition is used in the result.
"""
from math import ceil

import numpy as np

from scalar import series

V = .25
M = .1
KAPPA = 6.
T_MAX = .1
COURANT = 1.2
DISSIPATION = 1/128


def integral(a, dz):
    """Fourth-order cumulative quadrature with data at smaller radii.

    Use composite Simpson at even indices, followed by a cubic last
    subinterval at odd indices. Only the first subinterval looks ahead.
    """
    if len(a) < 5:
        raise ValueError("insufficient mesh")
    ans = np.empty_like(a)
    ans[0] = 0.
    ans[1] = dz*(9*a[0]+19*a[1]-5*a[2]+a[3])/24
    ans[2::2] = (dz/3)*np.cumsum(a[:-2:2]+4*a[1:-1:2]+a[2::2])
    ans[3::2] = ans[2:-1:2]+(dz/24)*(a[:-3:2]-5*a[1:-2:2]
                                       +19*a[2:-1:2]+9*a[3::2])
    return ans


def initial(z, kappa, v=V, mass=M):
    """Invert z = y/f(y) on the initial slice. q = dPhi/d(z^2)."""
    terms = series(2., v, mass, order=12)

    def fg(y):
        f, df = np.ones_like(y), np.zeros_like(y)
        for p, coef in terms:
            f += coef*y**p
            df += p*coef*y**(p-1)
        return f, df

    y = z.copy()
    for _ in range(9):
        f, df = fg(y)
        y -= (y-z*f)/(1-z*df)
    f, df = fg(y)
    if np.min(f-y*df) <= 0 or np.max(np.abs(y/f-z)) > 3e-14:
        raise ArithmeticError("failed inverse radial map")
    factor = v*f**3/(f-y*df)
    state = np.zeros((len(z), 2, 2))
    state[:, 0, 0] = factor*np.cos(kappa*y*y)
    state[:, 0, 1] = factor*np.sin(kappa*y*y)
    return state, (1-y*df/f)**2


def metric(state, z, mass=M):
    """F=1-z^2*m, lapse exp(-delta), radial light speed L=F exp(-delta)."""
    dens = np.sum(state*state, axis=(1, 2))
    dz = z[1]
    delta = integral(2*z**3*dens, dz)
    lapse = np.exp(-delta)
    m = (4*mass-integral(2*z*dens*lapse, dz))/lapse
    F = 1-z*z*m
    if np.min(F) <= 0:
        raise ValueError("mesh crossed the polar coordinate horizon")
    return F, m, F*lapse


def rhs(state, z, mass=M):
    """Fourth-order central difference. q is even, u is odd at z=0."""
    speed = metric(state, z, mass)[2]
    # Fluxes for q_t and u_t are speed*u and speed*q, respectively.
    g = state[:, ::-1, :]*speed[:, None, None]
    ghost = g[2:0:-1].copy()
    ghost[:, 0, :] *= -1
    full = np.concatenate((ghost, g))
    deriv = (full[:-4]-8*full[1:-3]+8*full[3:-1]-full[4:])/(12*z[1])
    deriv[1:, 0] += g[1:-2, 0]/z[1:-2, None]
    deriv[0, 0] *= 2
    deriv[0, 1] = 0
    # Sixth-difference Kreiss--Oliger dissipation suppresses a grid-scale
    # mode at the regular origin. Its local truncation error is O(dz^5).
    ghost_state = state[3:0:-1].copy()
    ghost_state[:, 1, :] *= -1
    p = np.concatenate((ghost_state, state))
    sixth = ((p[:-6]+p[6:])-6*(p[1:-5]+p[5:-1])
             +15*(p[2:-4]+p[4:-2])-20*p[3:-3])
    filtered = deriv[:-1]+(DISSIPATION/z[1])*sixth
    filtered[0, 1] = 0
    return filtered


def advance(state, z, dt, mass=M):
    """Discard three outer mesh points for each RK4 derivative."""
    a = rhs(state, z, mass)
    b = rhs(state[:-3]+dt*a/2, z[:-3], mass)
    c = rhs(state[:-6]+dt*b/2, z[:-6], mass)
    d = rhs(state[:-9]+dt*c, z[:-9], mass)
    return state[:-12]+dt*(a[:-9]+2*b[:-6]+2*c[:-3]+d)/6


def integrate(steps, kappa, v=V, mass=M, max_time=T_MAX, margin=.18,
              snapshots=None, initializer=initial):
    """Time series of the boundary scalar coefficients and mass constraint.

    With dt/dz=1.2 the mesh shrinks by 10 times the elapsed boundary time.
    Save the momentum constraint on the fixed near-boundary subinterval.
    """
    dt = max_time/steps
    dz = dt/COURANT
    ncheck = ceil(.75*margin/dz)
    z = np.arange(12*steps+ceil(margin/dz)+1)*dz
    state, F_ref = initializer(z, kappa, v, mass)
    discrepancy = np.max(np.abs(metric(state, z, mass)[0]-F_ref))
    values = []
    masses = []
    fluxes = []
    for i in range(steps+1):
        F, m, speed = metric(state, z, mass)
        if snapshots is not None:
            # Store m and the inverse redshift exponent on the fixed patch.
            snapshots.append(np.stack([m[:ncheck], -np.log(speed[:ncheck]/F[:ncheck])],
                                      axis=-1))
        dot = np.sum(state[:, 0]*state[:, 1], axis=1)
        masses.append(m[:ncheck])
        fluxes.append((-4*z*F*speed*dot)[:ncheck])
        values.append(state[0, 0].copy())
        if i < steps:
            state = advance(state, z, dt, mass)
            z = z[:-12]
    masses = np.asarray(masses)
    mdot = (masses[:-4]-8*masses[1:-3]+8*masses[3:-1]-masses[4:])/(12*dt)
    residual = np.max(np.abs(mdot-np.asarray(fluxes)[2:-2]))
    return np.asarray(values), discrepancy, residual


def scan():
    """The normalized excess must approach 4/3 as T approaches zero."""
    rows = []
    for n in (20, 40, 80, 160, 320, 640):
        straight, init0, err0 = integrate(n, 0.)
        bent, init1, err1 = integrate(n, KAPPA)
        for frac in (1, 2, 3, 4):
            i = n*frac//4
            time = T_MAX*frac/4
            ref, trial = straight[i] @ straight[i], bent[i] @ bent[i]
            norm = (trial-ref)/(V**2*KAPPA**2*time**4)
            rows.append([n, time, ref, trial, norm, -norm/120,
                         max(init0, init1), max(err0, err1)])
    result = np.asarray(rows)
    if np.max(result[:, 6]) > 4e-9 or np.max(result[:, 7]) > 1e-9:
        raise AssertionError("Einstein constraint residual outside tolerance")
    if np.max(np.abs(result[-4:, 4]-result[-8:-4, 4])) > 1e-7:
        raise AssertionError("late refinement failed")
    if abs(result[-1, 4]-1.32817954989) > 1e-8 or result[-1, 7] > 5e-11:
        raise AssertionError("high-resolution evolution regression failed")
    if abs(result[-4, 4]-4/3) > 4e-4:
        raise AssertionError("short-time prediction failed")
    # Every radial integral uses values from the retained patch only.
    # Changing the unused outer buffer leaves the boundary output unchanged.
    short = integrate(20, KAPPA, margin=.14)[0]
    np.testing.assert_allclose(short, integrate(20, KAPPA)[0], atol=1e-13, rtol=0)
    return rows
