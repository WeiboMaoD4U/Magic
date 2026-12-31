"""Conditional CFT benchmark, never a simulation of a D1-D5 vacuum.

The columns use the ideal circle expression. The error budget is an input to
the implication in the paper. The microscopic remainder is unknown.
"""
from math import cos, log, pi, sin, sinh

from rates import omega


def ideal(h_over_cutoff, circumference_over_h=64, tau=.02, allowance=.04):
    r = circumference_over_h
    eta = .25/cos(pi/r)**2
    base = 2*log(r*h_over_cutoff*sin(2*pi/r)/pi)

    def shift(t):
        return log(1+4*eta*(1-eta)*sinh(pi*t)**2)

    high, low = shift(.30), shift(.06)
    A = (high-low)/6
    B = (2*base+high+low)/12
    g = ((2-tau)*(base+high)-(2+tau)*(base+low))/12
    if abs(g-(A-B*tau)) > 1e-13:
        raise AssertionError("circle expression failed")
    # Each interval has |t_min|/|t_max| = 2/3. Use the same tau for both.
    rate = omega(2/3)*tau*max(0, g-allowance)/2
    opt = (A-allowance)/(2*B)
    if not 0 < opt < 1:
        raise ValueError("interior optimum needs a smaller error allowance")
    best = omega(2/3)*(A-allowance)**2/(8*B)
    return [h_over_cutoff, eta, base, A, B, tau, g, allowance, rate, opt, best]


def scan():
    rows = [ideal(2**k) for k in (4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24)]
    main = rows[3]
    if abs(main[6]-.063573035749) > 1e-12 or abs(main[8]-3.02179053017e-5) > 1e-14:
        raise AssertionError("benchmark changed")
    if rows[-1][8] != 0 or any(b[-1] >= a[-1] for a, b in zip(rows, rows[1:])):
        raise AssertionError("cutoff dependence changed")
    return rows
