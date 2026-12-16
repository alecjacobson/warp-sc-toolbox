"""Mixed precision queries for canonical Schwarz–Christoffel maps.

These device functions accept and return vec2f points. The solved map
stays in double precision. Subtracting each prevertex before converting
to float preserves gaps smaller than one float ulp in the quadrature.
Each factor's logarithm and argument use FP32, with FP64 accumulation,
quadrature weights, and Newton updates.

Use the double precision API for resolving individual crowded prevertices,
extreme scales, or high accuracy near singularities. Point gradients are
not supported by these mixed precision functions.
"""

import warp as wp

from .canonical import EXTERIOR, HALF_PLANE, MapData, _nearest, _seed, _step
from .core import C, D, cexp, conj, div, mul

_EPS32 = wp.constant(D(1.1920928955078125e-7))


@wp.func
def _product_mixed(m: MapData, point: C, singular: int):
    exponent = C()
    for i in range(m.q.shape[1] // 2 - 1):
        if m.beta[i] == D(0):
            continue
        term = point - m.z[i]
        if m.kind != HALF_PLANE:
            # Disk prevertices are unit vectors, so 1/z_i = conjugate(z_i).
            term = -mul(term, conj(m.z[i]))
        angle = wp.atan2(wp.float32(term[1]), wp.float32(term[0]))
        log_abs = float(0.0)
        if i != singular:
            log_abs = wp.log(wp.float32(wp.length(term)))
        exponent += m.beta[i] * C(D(log_abs), D(angle))
    result = cexp(exponent)
    if m.kind == EXTERIOR:
        result = div(result, mul(point, point))
    return result


@wp.func
def derivative_mixed(m: MapData, point: wp.vec2f) -> wp.vec2f:
    """Evaluate the complex derivative at a regular point using FP32 factor logarithms."""
    return wp.vec2f(mul(m.c[0], _product_mixed(m, C(point), -1)))


@wp.func(inline=False)
def _integrate_mixed(m: MapData, start: C, stop: C, singular: int):
    # Clip exterior panels near the pole as well as near prevertices.
    total = C()
    n = m.q.shape[1] // 2 - 1
    index = singular
    left = start
    for panel in range(128):
        delta = stop - left
        if wp.length_sq(delta) == D(0):
            return total
        fraction = _step(m, left, stop, index)
        if m.kind == EXTERIOR:
            max_length = wp.max(D(2) * wp.length(stop), wp.length(left) * D(0.5))
            fraction = wp.min(fraction, max_length / wp.length(delta))
        half = (D(0.5) * fraction) * delta
        column = wp.where(index < 0, n, index)
        scale = D(1)
        if index >= 0:
            scale = wp.pow(wp.length(half), m.beta[index])
        subtotal = C()
        for j in range(m.q.shape[0]):
            node = left + half * (D(1) + m.q[j, column])
            subtotal += m.q[j, column + n + 1] * _product_mixed(m, node, index)
        total += mul(half, subtotal) * scale
        if fraction >= D(1):
            return total
        left += D(2) * half
        index = -1
    return C(D(wp.nan), D(wp.nan))


@wp.func(inline=False)
def _forward_mixed(m: MapData, point: C):
    if m.kind == HALF_PLANE and wp.isinf(point):
        return m.w[m.z.shape[0] - 1]
    if m.kind == EXTERIOR and wp.length(point) < m.tol:
        return C(D(wp.inf), D(0))
    i = _nearest(m.z, point)
    if wp.length(m.z[i] - point) < m.tol:
        return m.w[i]
    if wp.isfinite(m.w[i]):
        integral = _integrate_mixed(m, m.z[i], point, i)
    else:
        mid = C()
        if m.kind == HALF_PLANE:
            i += wp.where(point[0] < m.z[i][0], -1, 1)
            mid = D(0.5) * (m.z[i] + point)
        else:
            i = 0
        integral = _integrate_mixed(m, m.z[i], mid, i) - _integrate_mixed(m, point, mid, -1)
    return m.w[i] + mul(m.c[0], integral)


@wp.func
def _in_domain(m: MapData, point: C):
    if m.kind == HALF_PLANE:
        return point[1] >= D(0)
    return wp.length(point) <= D(1) + _EPS32


@wp.func
def forward_map_mixed(m: MapData, point: wp.vec2f) -> wp.vec2f:
    """Map one FP32 point with a solved disk, half-plane or exterior map.

    Allow one FP32 epsilon around the unit circle for rounded boundary
    coordinates. Return NaN for points outside the canonical domain.
    """
    if not _in_domain(m, C(point)):
        return wp.vec2f(wp.nan, wp.nan)
    return wp.vec2f(_forward_mixed(m, C(point)))


@wp.func(inline=False)
def _refine_mixed(m: MapData, target: C, initial: C, tol: D):
    point = initial
    for iteration in range(32):
        residual = target - _forward_mixed(m, point)
        if wp.length(residual) <= tol:
            rounded = wp.vec2f(point)
            # A good FP64 iterate need not yield a representable FP32
            # solution near a crowded corner. Check the returned value.
            if _in_domain(m, C(rounded)) and wp.length(target - _forward_mixed(m, C(rounded))) <= tol:
                return rounded, True
        step = div(residual, mul(m.c[0], _product_mixed(m, point, -1)))
        if not wp.isfinite(step):
            break
        for damping in range(32):
            if _in_domain(m, point + step):
                break
            step *= D(0.5)
        if point == point + step or not _in_domain(m, point + step):
            break
        point += step
    return wp.vec2f(wp.nan, wp.nan), False


@wp.func(inline=False)
def inverse_map_mixed(m: MapData, target: wp.vec2f):
    """Return an FP32 preimage and a convergence flag for one polygon point.

    The mixed forward residual at the rounded answer must fit eight FP32
    epsilons times the larger of the map constant magnitude and the distance
    to the nearest target vertex. Exact vertex queries return the rounded
    prevertex directly. A failed solve returns NaN and False.
    """
    if m.kind == EXTERIOR and wp.isinf(target):
        return wp.vec2f(), True
    if not wp.isfinite(target):
        return wp.vec2f(wp.nan, wp.nan), False
    w = C(target)
    nearest = _nearest(m.w, w)
    if target == wp.vec2f(m.w[nearest]):
        return wp.vec2f(m.z[nearest]), True
    tol = D(8) * _EPS32 * wp.max(wp.length(m.c[0]), wp.length(w - m.w[nearest]))
    seed = C()
    if m.kind == HALF_PLANE:
        seed = C(D(0), D(1))
    elif m.kind == EXTERIOR:
        seed = _seed(m, w)
    n = m.z.shape[0]
    for attempt in range(4):
        if attempt > 0:
            j = (nearest + n + wp.where(attempt == 3, -1, attempt - 1)) % n
            z = m.z[j]
            spacing = wp.min(wp.length(z - m.z[(j + 1) % n]), wp.length(z - m.z[(j + n - 1) % n]))
            if m.kind == HALF_PLANE:
                seed = C(D(0), D(4))
                if wp.isfinite(z):
                    seed = z + C(D(0), spacing * D(0.25))
            else:
                seed = z * (D(1) - spacing * D(0.25))
        point, ok = _refine_mixed(m, w, seed, tol)
        if ok:
            return point, True
    return wp.vec2f(wp.nan, wp.nan), False
