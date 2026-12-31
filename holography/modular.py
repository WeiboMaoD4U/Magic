"""Five-qubit Choi example and bounds from instantaneous modular flow.

Each party in the many-copy statement may use a joint unitary on *all*
of its copies. Nothing here simulates a nonlinear map as a quantum gate.
The companion rates.py evaluates the exponential bounds.
"""
from itertools import product
from math import cos, log, pi, sin, sqrt

import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
AB, BC = (0, 1), (1, 2)
J_EXACT = log(5)**2 / 6


def choi(sign):
    """Return |J> on A,B,C,D. D purifies two classical labels coherently."""
    if sign not in (1, -1, 0):
        raise ValueError("use sign +/-1 or the real control 0")
    m = np.array([5., 2+1j*sign]) / sqrt(30)
    if sign == 0:
        m = np.array([cos(pi/8), sin(pi/8)])
    state = np.zeros((2, 2, 2, 4), dtype=complex)
    for a, c in product(range(2), repeat=2):
        b = (Z if a else I) @ (X if c else I) @ m
        state[a, :, c, 2*a+c] = b/2
    return state


def flatten(v, region):
    order = tuple(region) + tuple(i for i in range(v.ndim) if i not in region)
    perm = v.transpose(order)
    mat = perm.reshape(int(np.prod(perm.shape[:len(region)])), -1)
    return mat, perm.shape, np.argsort(order)


def reduced(v, region):
    mat, _, _ = flatten(v, region)
    return mat @ mat.conj().T


def modular_tangent(v, region):
    """K_region(v) v using the supported singular values, with K = -log rho."""
    mat, dims, inv = flatten(v, region)
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    active = s > 0
    b = np.zeros_like(s)
    b[active] = -2*s[active]*np.log(s[active])
    return ((u*b) @ vh).reshape(dims).transpose(inv)


def current(v):
    return -2*np.vdot(modular_tangent(v, AB), modular_tangent(v, BC)).imag


def step(v, region, t):
    """Update the marginal on every call. On zero singular values return 0."""
    mat, dims, inv = flatten(v, region)
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    active = s > 0
    b = np.zeros_like(s, dtype=complex)
    b[active] = s[active]*np.exp(2j*t*np.log(s[active]))
    return ((u*b) @ vh).reshape(dims).transpose(inv)


def pauli_means(v):
    state = v.ravel()
    result = []
    for word in product((I, X, Y, Z), repeat=5):
        op = word[0]
        for factor in word[1:]:
            op = np.kron(op, factor)
        result.append(np.vdot(state, op @ state).real)
    return np.asarray(result)


def group_copies(v, w):
    """Reorder v x w as (AA'),(BB'),(CC'),(DD')."""
    return np.tensordot(v, w, axes=0).transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(
        tuple(x*y for x, y in zip(v.shape, w.shape))
    )


def separate_current(v):
    """Independent implementation using the physical three-qubit marginals."""
    def K(rho):
        p, u = np.linalg.eigh(rho)
        if p.min() <= 0:
            raise ValueError("test needs both cuts faithful")
        return -(u*np.log(p)) @ u.conj().T

    x = np.kron(K(reduced(v, AB)), I)
    y = np.kron(I, K(reduced(v, BC)))
    return (1j*np.trace(reduced(v, (0, 1, 2)) @ (x@y-y@x))).real


def self_test():
    plus, minus = choi(1), choi(-1)
    np.testing.assert_allclose(plus.conj(), minus)
    P, Q, R = np.kron(Z, np.kron(X, I)), np.kron(I, np.kron(Z, Z)), np.kron(Z, np.kron(Y, Z))
    for v, sign in [(plus, 1), (minus, -1)]:
        np.testing.assert_allclose(reduced(v, (3,)), np.eye(4)/4, atol=5e-15)
        expected = (np.eye(8)+2*(P+Q)/3+sign*R/3)/8
        np.testing.assert_allclose(reduced(v, (0, 1, 2)), expected, atol=5e-15)
        np.testing.assert_allclose([current(v), separate_current(v)],
                                   sign*J_EXACT, atol=5e-15)
        np.testing.assert_allclose(step(step(v, BC, .18), BC, -.18), v, atol=1e-14)
    a, b = pauli_means(plus), pauli_means(minus)
    np.testing.assert_allclose(abs(a), abs(b), atol=1e-14)
    np.testing.assert_allclose(-log(np.sum(a**4)/32), log(27/19), atol=1e-14)
    # Check all nonempty subsets of the five individual qubits.
    for mask in range(1, 32):
        cut = tuple(i for i in range(5) if mask & (1 << i))
        marg = [reduced(s.reshape((2,)*5), cut) for s in (plus, minus)]
        np.testing.assert_allclose(np.linalg.eigvalsh(marg[0]),
                                   np.linalg.eigvalsh(marg[1]), atol=1e-14)
    # Verify tensorization and the response at finite size directly.
    for v in (plus, minus):
        double = group_copies(plus, v)
        np.testing.assert_allclose(step(double, BC, .13),
                                   group_copies(step(plus, BC, .13), step(v, BC, .13)),
                                   atol=3e-14)
        np.testing.assert_allclose(current(double), current(plus)+current(v),
                                   atol=1e-13)
    real = choi(0)
    np.testing.assert_allclose(current(real), 0., atol=1e-14)
    # Random full-rank states, plus checks of covariance and overlap bound.
    rng = np.random.default_rng(12587)
    for _ in range(12):
        w = rng.normal(size=plus.shape)+1j*rng.normal(size=plus.shape)
        w /= np.linalg.norm(w)
        np.testing.assert_allclose(current(w), separate_current(w), atol=2e-14)
        unit = []
        for dim in w.shape:
            raw = rng.normal(size=(dim, dim))+1j*rng.normal(size=(dim, dim))
            unit.append(np.linalg.qr(raw)[0])
        def rotate(v):
            return np.einsum('ia,jb,kc,ld,abcd->ijkl', *unit, v)
        np.testing.assert_allclose(step(rotate(w), BC, .07), rotate(step(w, BC, .07)),
                                   atol=5e-14)
        for h in (0.2, 0.01, 1e-4):
            delta = np.vdot(step(plus, AB, h), step(w, AB, h))-np.vdot(plus, w)
            if abs(delta) > 2*h + 1e-14:
                raise AssertionError("overlap bound failed")
    return J_EXACT
