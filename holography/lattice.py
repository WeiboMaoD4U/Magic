"""Signed test from a free fermion chain, with an independent Fock-space check.

This is a c=1 check of the boundary formula, not a simulation of quantum gravity.
Lattice spacing and Fermi velocity are 1. We write C_ij = <c_j^dagger c_i>.
"""
import numpy as np

from geometry import diagonal, thermal_ratio


def correlation(size, beta_left, beta_right, modes=32768):
    if modes < 2*size:
        raise ValueError("increase the Fourier grid")
    k = (2*np.pi/modes) * np.arange(modes)
    beta = (beta_left + beta_right + (beta_right-beta_left)*np.sin(k))/2
    # epsilon(k) = -cos(k), group velocity sin(k).
    n = 0.5 + 0.5*np.tanh(0.5*beta*np.cos(k))
    r = np.arange(size)
    return np.fft.ifft(n)[np.subtract.outer(r, r)]


def entropy(values):
    a = np.clip(values, 0, 1)
    a = a[(a > 0) & (a < 1)]
    return -a@np.log(a) - (1-a)@np.log1p(-a)


def observables(length, b_l=4., b_r=2., modes=32768, floor=1e-12):
    """Three adjacent length-l intervals with beta_{L,R}/l fixed."""
    c = correlation(3*length, b_l*length, b_r*length, modes)
    # Translation invariance gives identical one-body K on AB and BC.
    w, v = np.linalg.eigh(c[:2*length, :2*length])
    u = np.clip(w, floor, 1-floor)
    K = (v*(np.log1p(-u)-np.log(u))) @ v.conj().T
    J = -2*np.trace(c[length:, :2*length] @ K[:, length:] @ K[:length, :]).imag
    s1 = entropy(np.linalg.eigvalsh(c[:length, :length]))
    s2 = entropy(w)
    s3 = entropy(np.linalg.eigvalsh(c))
    P = np.exp(12*(s1-s2))
    Q = np.exp(6*(s1+s3-2*s2))
    j = 3*J/np.pi
    return np.array([P, Q, j, diagonal(P, Q, j), diagonal(P, Q, 0)])


def many_body_check():
    """Build the three-site density matrix in Fock space without a commutator formula."""
    c = correlation(3, 4, 2)
    occ, v = np.linalg.eigh(c)
    # Slater determinant for each set of occupied normal modes.
    basis = [[a for a in range(3) if i & (1 << (2-a))] for i in range(8)]
    rho = np.zeros((8, 8), complex)
    for modes in basis:
        prob = np.prod([x if i in modes else 1-x for i, x in enumerate(occ)])
        ket = np.array([np.linalg.det(v[np.ix_(sites, modes)])
                        if len(sites) == len(modes) else 0.0 for sites in basis])
        rho += prob * np.outer(ket, ket.conj())
    np.testing.assert_allclose(np.trace(rho), 1, atol=1e-14)
    def k(m):
        w, u = np.linalg.eigh(m)
        return -(u*np.log(w)) @ u.conj().T
    tensor = rho.reshape((2,)*6)
    ab = np.trace(tensor, axis1=2, axis2=5).reshape(4, 4)
    bc = np.trace(tensor, axis1=0, axis2=3).reshape(4, 4)
    left, right = np.kron(k(ab), np.eye(2)), np.kron(np.eye(2), k(bc))
    J = (1j*np.trace(rho @ (left @ right - right @ left))).real
    np.testing.assert_allclose(3*J/np.pi, observables(1)[2], atol=2e-14)


def convergence():
    """Each pair consists of two independent chains. c_total=2 per chirality."""
    many_body_check()
    rows = []
    u, v = thermal_ratio(4), thermal_ratio(2)
    target = u-v
    for length in (4, 8, 16, 32, 64, 128, 256):
        values = observables(length)
        p, q, j, same, opposite = values
        reverse = observables(length, 2, 4)
        np.testing.assert_allclose(reverse, values*[1, 1, -1, 1, 1],
                                   atol=3e-9, rtol=0)
        if length in (4, 32, 256):
            flipped = correlation(3*length, 2*length, 4*length)
            np.testing.assert_allclose(flipped, correlation(3*length, 4*length,
                                                           2*length).conj(),
                                       atol=2e-14)
        sensitivity = max(np.max(np.abs(values-observables(length, floor=cut)))
                          for cut in (1e-10, 1e-14))
        grid_change = np.max(np.abs(values-observables(length, modes=65536)))
        rows.append([length, p, q, j, target, same, opposite,
                     target**2, sensitivity, grid_change])
    if max(row[8] for row in rows) > 1e-6 or max(row[9] for row in rows) > 1e-7:
        raise AssertionError("regulator scan outside expected range")
    np.testing.assert_allclose(rows[-1][2:4], [(1-u)*(1-v), target], atol=3e-6, rtol=0)
    np.testing.assert_allclose(rows[-1][5:7], [0, target**2], atol=1e-6, rtol=0)
    return rows
