"""Small rational checks of the short-interval and time-expansion coefficients.

These test coefficient matching, not the existence of a holographic dual.
All algebra uses the standard library. Units set the AdS radius to one.
"""
from fractions import Fraction as F
from math import factorial


def check(lhs, rhs):
    if lhs != rhs:
        raise AssertionError((lhs, rhs))


def log_sinhc(k):
    """Coefficients through l^4 in log(sinh(k*l)/(k*l))."""
    x2 = F(k**2, factorial(3))
    return x2, F(k**4, factorial(5))-x2*x2/2


def tilt(a, b, boost):
    """boost = exp(chi), taken rational. Check both l^2 and l^4."""
    a, b, boost = F(a), F(b), F(boost)
    mean = (a*a+b*b)/2
    scalar2 = (a*a-b*b)**2/3
    sint5 = F(2)
    # Integral of sin^5 on [0,pi], by reduction from sin^1.
    for i in (3, 5):
        sint5 *= F(i-1, i)
    geodesic = -scalar2*sint5/(8*2**4)
    check(geodesic, -scalar2/120)
    length2 = length4 = black2 = black4 = F(0)
    for k in (boost, 1/boost):
        for scale in (a, b):
            s2, s4 = log_sinhc(scale*k)
            length2 += s2/2
            length4 += s4/2
        black2 += mean*k**2/6
        black4 -= mean**2*k**4/180
    check(length2, black2)
    diff = length4-(black4+geodesic)
    cosh4 = (boost**4+boost**-4)/2
    check(diff, -(a*a-b*b)**2*(cosh4-1)/360)
    return diff


def scalar_norm4(v, k, mass):
    """Time^4 coefficient of |v(t)|^2 for a two-component massless field.

    The initial radial derivative is 2*v*y*(cos(k*y^2),sin(k*y^2)).
    Insert its integrated series in the wave equation in radial gauge.
    """
    v, k, mass = F(v), F(k), F(mass)
    lead = [v, F(0)]
    sub = [F(0), k*v/2]
    third = [-k*k*v/6, F(0)]
    # A*B = 1 - (M^2+v^2/4)y^4 + O(y^6). Dots are time derivatives.
    second = [8*w for w in sub]
    fourth = [8*(24*u-8*(mass**2+v*v/4)*x-2*mass*d)
              for u, x, d in zip(third, lead, second)]
    return sum(x*d4/12+d2*d2/4 for x, d2, d4 in zip(lead, second, fourth))


def verify():
    for a, b in ((1, 1), (1, 2), (F(5, 4), F(1, 3))):
        for boost in (F(2, 3), 1, F(4, 3), 2):
            tilt(a, b, boost)
    for v in (F(2, 3), 1, F(-3, 5)):
        for k in (0, 1, -2):
            for mass in (F(1, 8), 3):
                diff = scalar_norm4(v, k, mass)-scalar_norm4(v, 0, mass)
                check(-diff/120, -F(1, 90)*v**2*k**2)
    # Expansion of the algebraic residual at a massless scalar perturbation.
    p = -F(2, 16)*(1-2**4)/120
    q = -F(9, 16)*(1+3**4-2*2**4)/120
    check(-3*p-q, F(3, 16))
    return tilt(1, 2, 2)
