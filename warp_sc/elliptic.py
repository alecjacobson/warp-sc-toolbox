"""Elliptic functions for rectangle maps, following Driscoll's SC Toolbox."""

import warp as wp

from .core import PI, clog, div, mul

_EPS = wp.constant(wp.float64(2.220446049250313e-16))
_Landen = wp.types.vector(length=16, dtype=wp.float64)


@wp.func
def _agm_k(b0: wp.float64):
    # Arithmetic-geometric mean iteration for K(1 - b0^2).
    a = wp.float64(1)
    b = b0
    factor = wp.float64(1)
    for _ in range(64):
        next_a = (a + b) * wp.float64(0.5)
        next_b = wp.sqrt(a * b)
        c = (a - b) * wp.float64(0.5)
        a = next_a
        b = next_b
        factor *= wp.float64(2)
        if factor * c * c <= _EPS:
            break
    return PI / (wp.float64(2) * a)


@wp.func
def ellipkkp(length: wp.float64):
    """Return the elliptic quarter periods K and K' for m = exp(-2*pi*length)."""
    if length > wp.float64(10):
        return PI * wp.float64(0.5), PI * length + wp.log(wp.float64(4))
    m = wp.exp(-wp.float64(2) * PI * length)
    if m == wp.float64(1):
        return wp.float64(wp.inf), PI * wp.float64(0.5)
    return _agm_k(wp.sqrt(wp.float64(1) - m)), _agm_k(wp.sqrt(m))


@wp.func
def ellipjc(point: wp.vec2d, length: wp.float64):
    """Evaluate Jacobi sn, cn and dn on a complex point of the rectangle."""
    _k, kp = ellipkkp(length)
    high = point[1] > kp * wp.float64(0.5)
    u = point
    if high:
        u = wp.vec2d(wp.float64(0), kp) - point
    root_m = wp.exp(-PI * length)
    m = root_m * root_m
    one = wp.vec2d(wp.float64(1), wp.float64(0))
    # Descending Landen transformation. Store the moduli to undo it in reverse order.
    stack = _Landen()
    depth = int(0)
    while m >= wp.float64(4) * _EPS and depth < 16:
        root = wp.sqrt(wp.float64(1) - m)
        kappa = m / ((wp.float64(1) + root) * (wp.float64(1) + root))
        stack[depth] = kappa
        u = u / (wp.float64(1) + kappa)
        m = kappa * kappa
        depth += 1
    sine = wp.vec2d(wp.sin(u[0]) * wp.cosh(u[1]), wp.cos(u[0]) * wp.sinh(u[1]))
    cosine = wp.vec2d(wp.cos(u[0]) * wp.cosh(u[1]), -wp.sin(u[0]) * wp.sinh(u[1]))
    correction = (mul(sine, cosine) - u) * (m * wp.float64(0.25))
    sn = sine + mul(correction, cosine)
    cn = cosine - mul(correction, sine)
    dn = one - mul(sine, sine) * (m * wp.float64(0.5))
    while depth > 0:
        depth -= 1
        modulus = stack[depth]
        term = mul(sn, sn) * modulus
        denom = one + term
        sn = div(sn * (wp.float64(1) + modulus), denom)
        cn = div(mul(cn, dn), denom)
        dn = div(one - term, denom)
    if high:
        denom_high = sn * root_m
        return -div(one, denom_high), div(wp.vec2d(-dn[1], dn[0]), denom_high), div(wp.vec2d(-cn[1], cn[0]), sn)
    return sn, cn, dn


@wp.func
def r2strip(point: wp.vec2d, length: wp.float64):
    """Return the image in the unit-height strip and the complex derivative."""
    sn, cn, dn = ellipjc(point, length)
    sn = wp.vec2d(sn[0], wp.max(wp.float64(0), sn[1]))
    value = clog(sn) / PI
    return wp.vec2d(value[0], wp.clamp(value[1], wp.float64(0), wp.float64(1))), div(mul(cn, dn), sn) / PI
