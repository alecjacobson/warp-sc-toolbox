"""Schwarz–Christoffel mapping of the infinite strip and the rectangle.

Rectangle maps use the same strip integral after a change of variables.
Their extra two strip ends have exponent zero and need no quadrature columns.
"""

import math

import numpy as np
import warp as wp

from .broyden import nesolve
from .core import PI, Polygon, _binding_argument, as_complex, cexp, clog, div, mul, scqdata, to_numpy
from .elliptic import _EPS, ellipkkp, r2strip
from .fix import scaddvtx, scfix


@wp.struct
class StripData:
    w: wp.array[wp.vec2d]
    beta: wp.array[wp.float64]
    z: wp.array[wp.vec2d]
    qdat: wp.array2d[wp.float64]
    constant: wp.array[wp.vec2d]
    # Rectangle boundary points and (L, K, Kp). Strip maps have K = Kp = 0.
    rect_z: wp.array[wp.vec2d]
    periods: wp.array[wp.vec3d]
    indices: wp.vec4i
    rectangle: bool
    tol: wp.float64
    _batch_rectangle: bool


@wp.func
def _boundary_log_magnitude(x: wp.float64, same_side: bool):
    # On a strip boundary, x is the absolute horizontal separation
    # times pi/2. Above 19 the exp(-2x) correction is below FP64 roundoff.
    if x >= wp.float64(19):
        return x - wp.log(wp.float64(2))
    if same_side:
        return wp.log(wp.sinh(x))
    return wp.log(wp.cosh(x))


@wp.func
def _strip_log_factor(delta: wp.vec2d, upper: bool):
    """Return the logarithm of one finite strip factor with the boundary phase convention."""
    half_pi = PI * wp.float64(0.5)
    t = delta * half_pi
    if upper:
        t = -t
    if wp.abs(t[0]) > wp.float64(40):
        value = (t - wp.vec2d(wp.float64(0), half_pi)) * wp.sign(t[0])
        value[0] -= wp.log(wp.float64(2))
        return value
    return clog(wp.vec2d(wp.cosh(t[0]) * wp.sin(t[1]), -wp.sinh(t[0]) * wp.cos(t[1])))


@wp.func
def _strip_product(s: StripData, origin: wp.vec2d, point: wp.vec2d, singularity: int):
    exponent = wp.vec2d()
    theta = wp.float64(0)
    half_pi = PI * wp.float64(0.5)
    for i in range(s.z.shape[0]):
        zi = s.z[i]
        beta = s.beta[i]
        if wp.isinf(zi[0]):
            theta -= wp.sign(zi[0]) * beta
        elif beta != wp.float64(0):
            delta = point - (zi - origin)
            value = _strip_log_factor(delta, zi[1] != wp.float64(0))
            if i == singularity:
                value[0] -= wp.log(wp.length(delta))
            exponent += value * beta
    return cexp((origin + point) * (half_pi * theta) + exponent)


@wp.func
def stderiv(s: StripData, point: wp.vec2d, singularity: int):
    """Return the unscaled integrand, factoring off one endpoint singularity (-1 for none)."""
    return _strip_product(s, wp.vec2d(), point, singularity)


@wp.func
def _horizontal_step(s: StripData, a: wp.vec2d, b: wp.vec2d):
    # Restrict the horizontal path so the quadrature ellipse avoids nearby poles.
    alpha = wp.float64(0.75)
    scale = wp.float64(1) - alpha * alpha
    distance = wp.abs(b[0] - a[0])
    direction = wp.sign(b[0] - a[0])
    for i in range(s.z.shape[0]):
        dx = (s.z[i][0] - a[0]) * direction
        dy = wp.abs(s.z[i][1] - a[1])
        if dx > wp.float64(0) and wp.isfinite(dx):
            bound = dy / alpha
            if dx > bound:
                bound = (dx - wp.sqrt(alpha * alpha * dx * dx - scale * dy * dy)) / scale
            distance = wp.min(distance, bound)
    if distance < wp.abs(b[0] - a[0]):
        return a + wp.vec2d(direction * distance, wp.float64(0))
    return b


@wp.func(inline=False)
def _stquad_rows(s: StripData, a: wp.vec2d, b: wp.vec2d, singularity: int, horizontal: bool, first: int, stride: int):
    # Panel boundaries depend only on geometry. A tile can evaluate the
    # same panels with disjoint rows and reduce once after the last panel.
    n = s.z.shape[0]
    total = wp.vec2d()
    start = a
    index = singularity
    for _ in range(256):
        if start == b:
            return total
        target = b
        if horizontal:
            target = _horizontal_step(s, start, b)
        nearest = wp.float64(wp.inf)
        for i in range(n):
            if i != index:
                nearest = wp.min(nearest, wp.length(s.z[i] - start))
        limit = wp.float64(2) * nearest
        if index >= 0 and s._batch_rectangle:
            # At a narrow waist the nearest prevertex can switch sides.
            # A smaller singular panel reduces the jump seen by Newton.
            limit = wp.float64(1.75) * nearest
        if limit < wp.length(target - start):
            target = start + (target - start) * (limit / wp.length(target - start))
        if target == start or not wp.isfinite(target):
            break
        half = (target - start) * wp.float64(0.5)
        column = n
        scale = wp.float64(1)
        if index >= 0:
            column = index
            scale = wp.pow(wp.length(half), s.beta[index])
        for q in range(first, s.qdat.shape[0], stride):
            point = half * s.qdat[q, column] + (target + start) * wp.float64(0.5)
            weight = half * (scale * s.qdat[q, column + n + 1])
            total += mul(stderiv(s, point, index), weight)
        index = -1
        start = target
    return wp.vec2d(wp.float64(wp.nan))


@wp.func
def stquad(s: StripData, a: wp.vec2d, b: wp.vec2d, singularity: int, horizontal: bool):
    """Integrate from a to b, using the zero-based singularity column or -1 for a regular start."""
    return _stquad_rows(s, a, b, singularity, horizontal, 0, 1)


@wp.func(inline=False)
def _edge_integral(s: StripData, left: int, right: int, across: bool, horizontal: bool):
    a = s.z[left]
    b = s.z[right]
    if across:
        m1 = wp.vec2d(a[0], wp.float64(0.5))
        m2 = wp.vec2d(b[0], wp.float64(0.5))
        return stquad(s, a, m1, left, False) + stquad(s, m1, m2, -1, True) - stquad(s, b, m2, right, False)
    mid = (a + b) * wp.float64(0.5)
    return stquad(s, a, mid, left, horizontal) - stquad(s, b, mid, right, horizontal)


@wp.func(inline=False)
def _stmap(s: StripData, point: wp.vec2d, source: wp.vec2d):
    # Rectangle corners compress distances quadratically. A strip-space
    # tolerance can collapse an entire neighborhood to a single vertex.
    tolerance = wp.pow(wp.float64(10), -wp.float64(s.qdat.shape[0]))
    boundary = s.rectangle and (
        wp.abs(source[0]) == s.periods[0][1] or source[1] == wp.float64(0) or source[1] == s.periods[0][2]
    )
    best = wp.float64(wp.inf)
    start = int(-1)
    near_infinity = wp.float64(wp.inf)
    for i in range(s.z.shape[0]):
        if point == s.z[i]:
            return s.w[i]
        distance = wp.length(point - s.z[i])
        if boundary:
            if source == s.rect_z[i]:
                return s.w[i]
        if not s.rectangle and distance < tolerance:
            return s.w[i]
        if not wp.isfinite(s.w[i]):
            near_infinity = wp.min(near_infinity, distance)
        elif distance < best:
            best = distance
            start = i
    if start < 0:
        return wp.vec2d(wp.float64(wp.nan))
    a = s.z[start]
    if near_infinity < best:
        m1 = wp.vec2d(a[0], wp.float64(0.5))
        m2 = wp.vec2d(point[0], wp.float64(0.5))
        integral = stquad(s, a, m1, start, False) + stquad(s, m1, m2, -1, True) - stquad(s, point, m2, -1, False)
    else:
        integral = stquad(s, a, point, start, False)
    return s.w[start] + mul(s.constant[0], integral)


@wp.func
def strip_map(s: StripData, point: wp.vec2d):
    """Map a point with imaginary part in [0, 1] to the polygon."""
    if point[1] <= -_EPS or point[1] >= wp.float64(1) + _EPS:
        return wp.vec2d(wp.float64(wp.nan))
    return _stmap(s, point, point)


@wp.func
def strip_derivative(s: StripData, point: wp.vec2d):
    """Return the complex derivative of the strip map."""
    return mul(s.constant[0], stderiv(s, point, -1))


@wp.func
def _rect_argument(s: StripData, point: wp.vec2d):
    # These two boundary midpoints map to infinitely distant strip ends.
    p = point
    top = wp.vec2d(wp.float64(0), s.periods[0][2])
    if wp.length(point) < wp.float64(2) * _EPS:
        p[0] += wp.float64(100) * _EPS
    if wp.length(point - top) < wp.float64(2) * _EPS:
        p -= top * (wp.float64(100) * _EPS)
    return r2strip(p, s.periods[0][0])


@wp.func
def _near_corner(s: StripData, point: wp.vec2d):
    # Limit local integration to the first quarter of either adjacent edge.
    if wp.abs(point[0]) > s.periods[0][1] - wp.float64(0.001):
        top = point[1] > wp.float64(0.5) * s.periods[0][2]
        left = point[0] < wp.float64(0)
        k = wp.where(left, wp.where(top, 2, 3), wp.where(top, 1, 0))
        i = s.indices[k]
        a = s.rect_z[i]
        distance = wp.length_sq(point - a)
        if distance < wp.float64(1e-6):
            n = s.w.shape[0]
            gap = wp.min(wp.length_sq(s.rect_z[(i + n - 1) % n] - a), wp.length_sq(s.rect_z[(i + 1) % n] - a))
            if wp.float64(16) * distance < gap:
                return i
    return -1


@wp.func
def _corner_argument(s: StripData, anchor: int, u: wp.vec2d):
    # log(cn(u)/dn(u))/pi is quadratic about a rectangle corner. Adding
    # it to the absolute strip coordinate can lose the entire displacement.
    # Keep it local through the integral and the derivative. The expansion
    # and its derivative have relative error O(|u|^4) for |u| < 0.001.
    m = wp.exp(-wp.float64(2) * PI * s.periods[0][0])
    scale = (m - wp.float64(1)) / PI
    if anchor == s.indices[1] or anchor == s.indices[2]:
        scale = -scale
    u2 = mul(u, u)
    correction = u2 * ((wp.float64(1) + m) / wp.float64(6))
    offset = (u2 + mul(u2, correction)) * (wp.float64(0.5) * scale)
    jac = (u + wp.float64(2) * mul(u, correction)) * scale
    return offset, jac


@wp.func(inline=False)
def _corner_map(s: StripData, anchor: int, u: wp.vec2d):
    if u == wp.vec2d():
        return s.w[anchor], wp.vec2d(wp.float64(wp.nan))
    offset, jac = _corner_argument(s, anchor, u)
    origin = s.z[anchor]
    half = offset * wp.float64(0.5)
    integral = wp.vec2d()
    for k in range(s.qdat.shape[0]):
        delta = half * (wp.float64(1) + s.qdat[k, anchor])
        integral += _strip_product(s, origin, delta, anchor) * s.qdat[k, s.w.shape[0] + 1 + anchor]
    value = s.w[anchor] + mul(s.constant[0], mul(half, integral) * wp.pow(wp.length(half), s.beta[anchor]))
    derivative = mul(jac, mul(s.constant[0], _strip_product(s, origin, offset, -1)))
    return value, derivative


@wp.func
def rect_map_raw(s: StripData, point: wp.vec2d):
    """Evaluate the rectangle integral without the domain check."""
    anchor = _near_corner(s, point)
    if anchor >= 0:
        value, _slope = _corner_map(s, anchor, point - s.rect_z[anchor])
        return value
    image, _derivative = _rect_argument(s, point)
    return _stmap(s, image, point)


@wp.func
def rect_map(s: StripData, point: wp.vec2d):
    """Map a rectangle point to its polygon, returning NaN outside."""
    if wp.abs(point[0]) > s.periods[0][1] + s.tol or point[1] < -s.tol or point[1] > s.periods[0][2] + s.tol:
        return wp.vec2d(wp.float64(wp.nan))
    return rect_map_raw(s, point)


@wp.func
def rect_derivative(s: StripData, point: wp.vec2d):
    """Return the complex derivative of the rectangle map."""
    anchor = _near_corner(s, point)
    if anchor >= 0:
        _value, slope = _corner_map(s, anchor, point - s.rect_z[anchor])
        return slope
    image, derivative = _rect_argument(s, point)
    return mul(derivative, strip_derivative(s, image))


@wp.func(inline=False)
def _newton(s: StripData, point: wp.vec2d, seed: wp.vec2d):
    guess = seed
    for _ in range(48):
        arg = guess
        jac = wp.vec2d(wp.float64(1), wp.float64(0))
        anchor = int(-1)
        if s.rectangle:
            anchor = _near_corner(s, guess)
        image = wp.vec2d()
        slope = wp.vec2d()
        if anchor >= 0:
            image, slope = _corner_map(s, anchor, guess - s.rect_z[anchor])
        else:
            if s.rectangle:
                arg, jac = _rect_argument(s, guess)
            image = _stmap(s, arg, guess)
        error = point - image
        if wp.length(error) < wp.max(s.tol * wp.float64(0.01), wp.float64(1e-14)):
            return guess, True
        if anchor < 0:
            slope = mul(jac, strip_derivative(s, arg))
        step = div(error, slope)
        candidate = guess + step
        if not wp.isfinite(candidate):
            break
        if s.rectangle:
            candidate[0] = wp.clamp(candidate[0], -s.periods[0][1], s.periods[0][1])
            candidate[1] = wp.clamp(candidate[1], wp.float64(0), s.periods[0][2])
        else:
            candidate[1] = wp.clamp(candidate[1], wp.float64(0), wp.float64(1))
        if candidate == guess:
            break
        guess = candidate
    return wp.vec2d(wp.float64(wp.nan)), False


@wp.func(inline=False)
def _inverse(s: StripData, point: wp.vec2d):
    n = s.z.shape[0]
    center = wp.vec2d()
    count = int(0)
    nearest = wp.float64(wp.inf)
    first = int(0)
    for i in range(n):
        if s.w[i] == point:
            if s.rectangle:
                return s.rect_z[i], True
            return s.z[i], True
        delta = wp.length(s.w[i] - point)
        if delta < nearest:
            first = i
            nearest = delta
        if wp.isfinite(s.z[i]):
            center += s.z[i]
            count += 1
    if nearest < wp.float64(3) * _EPS:
        if s.rectangle:
            return s.rect_z[first], True
        return s.z[first], True
    center = wp.vec2d(center[0] / wp.float64(count), wp.float64(0.5))
    if s.rectangle:
        center = wp.vec2d(wp.float64(0), s.periods[0][2] * wp.float64(0.5))
        # Near the ends of a long channel, even a small fraction of the
        # distance to the center can put every restart outside Newton's
        # basin. Approximate the local complex scale by a secant through
        # the neighbors of the nearest vertex, keeping both coordinates.
        prev = (first + n - 1) % n
        following = (first + 1) % n
        chord = s.w[following] - s.w[prev]
        if wp.isfinite(chord) and wp.length_sq(chord) > wp.float64(0):
            scale = div(s.rect_z[following] - s.rect_z[prev], chord)
            seed = s.rect_z[first] + mul(scale, point - s.w[first])
            if wp.isfinite(seed):
                seed[0] = wp.clamp(seed[0], -s.periods[0][1], s.periods[0][1])
                seed[1] = wp.clamp(seed[1], wp.float64(0), s.periods[0][2])
                candidate, solved = _newton(s, point, seed)
                if solved:
                    return candidate, True
    # Try the center, then start just inside a prevertex. Re-starts
    # allow Newton to reach a different arm of a non-convex domain.
    for trial in range(n + 1):
        guess = center
        if trial > 0:
            idx = (first + trial - 1) % n
            anchor = s.z[idx]
            if s.rectangle:
                anchor = s.rect_z[idx]
            elif wp.isinf(anchor[0]):
                anchor = center + wp.vec2d(wp.sign(anchor[0]) * wp.float64(2), wp.float64(0))
            guess = anchor + (center - anchor) * wp.float64(0.1)
        result, ok = _newton(s, point, guess)
        if ok:
            return result, True
    return wp.vec2d(wp.float64(wp.nan)), False


@wp.func
def strip_inverse(s: StripData, point: wp.vec2d):
    """Return a strip preimage and a convergence flag."""
    return _inverse(s, point)


@wp.func
def rect_inverse(s: StripData, point: wp.vec2d):
    """Return a rectangle preimage and a convergence flag."""
    return _inverse(s, point)


@wp.func
def _strip_transform(s: StripData, x: wp.array[wp.float64]):
    # The first lower prevertex fixes translation. Both boundaries use
    # logarithmic gaps, with a free horizontal displacement of the upper side.
    end = s.indices[1]
    s.z[0] = wp.vec2d(-wp.float64(wp.inf), wp.float64(0))
    s.z[1] = wp.vec2d()
    for i in range(2, end):
        s.z[i] = wp.vec2d(s.z[i - 1][0] + wp.exp(x[i - 2]), wp.float64(0))
    s.z[end] = wp.vec2d(wp.float64(wp.inf), wp.float64(0))
    s.z[end + 1] = wp.vec2d(x[end - 2], wp.float64(1))
    for i in range(end + 2, s.w.shape[0]):
        s.z[i] = wp.vec2d(s.z[i - 1][0] - wp.exp(x[i - 3]), wp.float64(1))


@wp.func
def _rect_transform(s: StripData, x: wp.array[wp.float64]):
    b = s.indices[1]
    c = s.indices[2]
    d = s.indices[3]
    s.z[0] = wp.vec2d()
    s.z[d] = wp.vec2d(wp.float64(0), wp.float64(1))
    for i in range(1, b):
        s.z[i] = wp.vec2d(s.z[i - 1][0] + wp.exp(x[i - 1]), wp.float64(0))
    for i in range(d - 1, c, -1):
        s.z[i] = wp.vec2d(s.z[i + 1][0] + wp.exp(x[i - 2]), wp.float64(1))
    low = s.z[b - 1][0]
    high = s.z[c + 1][0]
    delta = (low - high) * wp.float64(0.5)
    length = (low + high) * wp.float64(0.5) + wp.sqrt(delta * delta + wp.exp(wp.float64(2) * x[b - 1]))
    s.z[b] = wp.vec2d(length, wp.float64(0))
    s.z[c] = wp.vec2d(length, wp.float64(1))
    # Short edges wrap around the strip infinities. Trefethen's transform
    # expresses their normalized gaps as cumulative products.
    for side in range(2):
        first = b + 1
        stop = c
        offset = 1
        if side == 1:
            first = d + 1
            stop = s.z.shape[0]
            offset = 3
        product = wp.float64(1)
        total = wp.float64(1)
        for i in range(first, stop):
            s.z[i] = wp.vec2d(total, wp.float64(0))
            product *= wp.exp(-x[i - offset])
            total += product
        for i in range(first, stop):
            mid = wp.float64(2) * s.z[i][0] / total - wp.float64(1)
            real = wp.log(wp.max(wp.abs(mid), _EPS)) / PI
            if side == 0:
                real = length - real
                # The top edge runs right to left and crosses positive infinity.
                mid = -mid
            imag = wp.float64(0)
            if mid < wp.float64(0):
                imag = wp.float64(1)
            s.z[i] = wp.vec2d(real, imag)


@wp.func(inline=False)
def _residual(s: StripData, x: wp.array[wp.float64], out: wp.array[wp.float64]):
    n = s.z.shape[0]
    start = int(0)
    stop = n - 1
    reference = int(1)
    if s.rectangle:
        _rect_transform(s, x)
        if not wp.isfinite(s.w[n - 2]):
            stop = n
    else:
        _strip_transform(s, x)
        start = 1
        stop = n
        reference = n - 1
    base = _edge_integral(s, start, reference, not s.rectangle, True)
    scale = div(s.w[reference] - s.w[start], base)
    pos = int(0)
    prev = start
    for i in range(start + 1, stop):
        if not s.rectangle and i == s.indices[1]:
            prev = i + 1
            continue
        if i == prev or not wp.isfinite(s.w[i]):
            continue
        if s.rectangle and i == 1:
            prev = i
            continue
        across = i > prev + 1 or s.z[prev][1] != s.z[i][1]
        integral = _edge_integral(s, prev, i, across, True)
        ratio = div(mul(integral, scale), s.w[i] - s.w[prev])
        out[pos] = wp.log(wp.length(ratio))
        pos += 1
        if (i > prev + 1 or (i == 2 and not s.rectangle)) and pos < x.shape[0]:
            out[pos] = wp.atan2(ratio[1], ratio[0])
            pos += 1
        prev = i


@wp.func
def _init_strip(s: StripData, x: wp.array[wp.float64]):
    n = s.z.shape[0]
    end = s.indices[1]
    scale = (wp.length(s.w[n - 1] - s.w[1]) + wp.length(s.w[end - 1] - s.w[end + 1])) * wp.float64(0.5)
    lower = wp.float64(0)
    upper = wp.float64(0)
    for i in range(2, end):
        lower += wp.length(s.w[i] - s.w[i - 1]) / scale
    for i in range(end + 2, n):
        upper += wp.length(s.w[i] - s.w[i - 1]) / scale
    if end + 2 == n:
        upper = lower * wp.float64(0.5)
    if not wp.isfinite(lower + upper) or lower <= wp.float64(0) or upper <= wp.float64(0):
        span = (wp.length(s.w[end - 1] - s.w[1]) + wp.length(s.w[n - 1] - s.w[end + 1])) * wp.float64(0.5)
        for i in range(2, end):
            x[i - 2] = wp.log(span / wp.float64(end - 2))
        x[end - 2] = span
        for i in range(end + 2, n):
            x[i - 3] = wp.log(span / wp.float64(n - end - 2))
    else:
        ratio = wp.sqrt(lower / upper)
        for i in range(2, end):
            x[i - 2] = wp.log(wp.length(s.w[i] - s.w[i - 1]) / (scale * ratio))
        x[end - 2] = upper * ratio
        for i in range(end + 2, n):
            x[i - 3] = wp.log(wp.length(s.w[i] - s.w[i - 1]) * ratio / scale)


@wp.func
def _init_rect(s: StripData, x: wp.array[wp.float64]):
    n = s.z.shape[0]
    b = s.indices[1]
    c = s.indices[2]
    d = s.indices[3]
    length = wp.float64(0)
    width = wp.float64(0)
    mean = wp.float64(0)
    count = int(0)
    for i in range(n):
        edge_length = wp.length(s.w[(i + 1) % n] - s.w[i])
        if wp.isfinite(edge_length):
            mean += edge_length
            count += 1
    mean /= wp.float64(count)
    for i in range(n):
        edge = wp.length(s.w[(i + 1) % n] - s.w[i])
        if not wp.isfinite(edge):
            edge = mean
        if i < b or (i >= c and i < d):
            length += edge
        else:
            width += edge
    aspect = wp.min(length / width, wp.float64(100))
    if not wp.isfinite(aspect) or aspect <= wp.float64(0):
        aspect = wp.float64(1)
    lower = aspect / wp.float64(b)
    upper = aspect / wp.float64(d - c)
    for i in range(b - 1):
        x[i] = wp.log(lower)
    for i in range(c - 1, d - 2):
        x[i] = wp.log(upper)
    x[b - 1] = (wp.log(lower) + wp.log(upper)) * wp.float64(0.5)
    for side in range(2):
        count = c - b - 1
        start = b
        dx = lower
        if side == 1:
            count = n - d - 1
            start = d - 2
            dx = upper
        previous = wp.float64(1)
        for j in range(count):
            current = wp.exp(-PI * dx * wp.float64(j + 1))
            following = wp.exp(-PI * dx * wp.float64(j + 2))
            if j + 1 == count:
                following = -wp.float64(1)
            x[start + j] = wp.log((previous - current) / (current - following))
            previous = current


@wp.kernel(enable_backward=False)
def _initialize(s: StripData, x: wp.array[wp.float64]):
    if s.rectangle:
        _init_rect(s, x)
    else:
        _init_strip(s, x)


@wp.func
def _rect_prevertex(z: wp.vec2d, length: wp.float64, k: wp.float64, kp: wp.float64):
    # Invert the elliptic change of variables on the appropriate rectangle
    # edge. The real strip coordinate varies monotonically along each half-edge.
    sign = wp.float64(1)
    if z[1] != wp.float64(0):
        sign = -wp.float64(1)
    if z[0] == wp.float64(0):
        return wp.vec2d(sign * k, wp.float64(0))
    if z[0] == length:
        return wp.vec2d(sign * k, kp)
    vertical = z[0] > wp.float64(0) and z[0] < length
    top = z[0] > length
    low = wp.float64(0)
    high = k
    if vertical:
        high = kp
    result = wp.vec2d()
    for _ in range(60):
        mid = (low + high) * wp.float64(0.5)
        if vertical:
            result = wp.vec2d(sign * k, mid)
        elif top:
            result = wp.vec2d(sign * mid, kp)
        else:
            result = wp.vec2d(sign * mid, wp.float64(0))
        image, _jac = r2strip(result, length)
        if (image[0] < z[0]) != top:
            low = mid
        else:
            high = mid
    return result


@wp.kernel(enable_backward=False)
def _finish(s: StripData, x: wp.array[wp.float64]):
    start = int(1)
    if s.rectangle:
        _rect_transform(s, x)
        start = 0
        length = s.z[s.indices[1]][0]
        k, kp = ellipkkp(length)
        s.periods[0] = wp.vec3d(length, k, kp)
        for i in range(s.z.shape[0]):
            s.rect_z[i] = _rect_prevertex(s.z[i], length, k, kp)
    else:
        _strip_transform(s, x)
    base = _edge_integral(s, start, start + 1, False, False)
    s.constant[0] = div(s.w[start + 1] - s.w[start], base)


@wp.kernel(enable_backward=False)
def _accuracy(s: StripData, result: wp.array[wp.float64]):
    nearest = wp.float64(wp.inf)
    start = int(1)
    if s.rectangle:
        start = 0
    cross = int(-1)
    prev = int(-1)
    maximum = wp.float64(0)
    for i in range(s.z.shape[0]):
        if not wp.isfinite(s.w[i]) or wp.isinf(s.z[i][0]):
            continue
        if s.z[i][1] > wp.float64(0):
            distance = wp.abs(s.z[i][0] - s.z[start][0])
            if distance < nearest:
                nearest = distance
                cross = i
        if prev >= 0 and s.z[i][1] == s.z[prev][1]:
            if s.rectangle:
                mid = wp.vec2d((s.z[prev][0] + s.z[i][0]) * wp.float64(0.5), wp.float64(0.5))
                integral = stquad(s, s.z[prev], mid, prev, False) - stquad(s, s.z[i], mid, i, False)
            else:
                integral = _edge_integral(s, prev, i, i > prev + 1, True)
            error = wp.length(mul(s.constant[0], integral) - (s.w[i] - s.w[prev]))
            if not wp.isfinite(error):
                maximum = wp.float64(wp.inf)
            maximum = wp.max(maximum, error)
        prev = i
    if cross < 0:
        result[0] = wp.float64(wp.inf)
    else:
        integral_cross = _edge_integral(s, start, cross, not s.rectangle, False)
        error_cross = wp.length(mul(s.constant[0], integral_cross) - (s.w[cross] - s.w[start]))
        if not wp.isfinite(error_cross):
            maximum = wp.float64(wp.inf)
        result[0] = wp.max(maximum, error_cross)


@wp.kernel(enable_backward=False)
def _query(s: StripData, points: wp.array[wp.vec2d], operation: int, out: wp.array[wp.vec2d], status: wp.array[bool]):
    i = wp.tid()
    p = points[i]
    if operation == 1:
        value, ok = _inverse(s, p)
        out[i] = value
        status[i] = ok
    elif operation == 2:
        if s.rectangle:
            out[i] = rect_derivative(s, p)
        else:
            out[i] = strip_derivative(s, p)
    elif operation == 3:
        out[i] = rect_map_raw(s, p)
    elif s.rectangle:
        out[i] = rect_map(s, p)
    else:
        out[i] = strip_map(s, p)


@wp.kernel(enable_backward=False)
def _central_difference(
    plus: wp.array[wp.vec2d], minus: wp.array[wp.vec2d], h: wp.float64, column: int, out: wp.array2d[wp.vec2d]
):
    i = wp.tid()
    out[i, column] = (plus[i] - minus[i]) / (wp.float64(2) * h)


def _normalize(poly, indices, rectangle):
    """Rotate vertices to put the first strip end or rectangle corner first."""
    v, beta, labels = scfix("r" if rectangle else "st", poly.vertex, poly.angle - 1, indices, poly.device)
    if np.any(np.diff(labels) <= 0):
        raise ValueError("Indices must be distinct and in counterclockwise order")
    infinite = ~np.isfinite(v)
    if np.any(infinite != (beta <= -1)):
        raise ValueError("Infinite vertices require nonpositive angles and finite vertices require positive angles")
    if np.any(infinite & np.roll(infinite, 1)):
        raise ValueError("Infinite vertices must be separated by finite vertices")
    if rectangle:
        if infinite[0]:
            raise ValueError("The first rectangle corner must be finite")
    else:
        # The two adjacent finite chains anchor the cross-strip residual.
        # Insert flat vertices when the second end meets a ray.
        end = int(labels[1]) - 1
        if not np.isfinite(v[end - 1]):
            v, beta = scaddvtx(v, beta, end - 1)
            end += 1
        if not np.isfinite(v[end + 1]):
            v, beta = scaddvtx(v, beta, end)
        if not np.isfinite(v[-1]):
            v, beta = scaddvtx(v, beta, len(v) - 1)
        labels[1] = end + 1
    labels = tuple(int(i) - 1 for i in labels)
    return Polygon(v, beta + 1, device=poly.device), labels if rectangle else (*labels, 0, 0)


class _StripBase:
    def _construct(self, polygon, indices, tol, rectangle, previous=None):
        if not np.isfinite(tol) or tol <= 0 or tol >= 1:
            raise ValueError("Tolerance must be between zero and one")
        self.tol = float(tol)
        self.polygon, labels = _normalize(polygon, indices, rectangle)
        self.device = polygon.device
        self._accuracy = None
        n = len(self.polygon)
        beta = self.polygon.angle - 1
        s = StripData()
        s.w = as_complex(self.polygon.vertex, self.device)
        s.beta = wp.array(beta, dtype=wp.float64, device=self.device)
        s.z = wp.empty(n, dtype=wp.vec2d, device=self.device)
        s.rect_z = wp.empty(n if rectangle else 0, dtype=wp.vec2d, device=self.device)
        s.periods = wp.zeros(1, dtype=wp.vec3d, device=self.device)
        s.constant = wp.empty(1, dtype=wp.vec2d, device=self.device)
        s.qdat = scqdata(beta, max(4, math.ceil(-math.log10(tol))), self.device)
        s.indices = wp.vec4i(*labels)
        s.rectangle = rectangle
        s.tol = self.tol
        s._batch_rectangle = False  # Retain the reference quadrature for vertex derivatives.
        self.data = s
        if previous is None:
            self._x = wp.empty(n - 3, dtype=wp.float64, device=self.device)
            wp.launch(_initialize, 1, inputs=[s, self._x], device=self.device)
        else:
            if previous.corners() != labels:
                raise ValueError("Continuation cannot change the rectangle corners")
            self._x = wp.clone(previous._x, device=self.device)
        nesolve(
            _residual,
            s,
            self._x,
            tol=tol,
            maxiter=100 * (n - 3),
            digits=s.qdat.shape[0],
            step_tol=min(np.finfo(float).eps ** (2 / 3), tol / 10) if rectangle else tol / 10,
        )
        wp.launch(_finish, 1, inputs=[s, self._x], device=self.device)

    @property
    def prevertex(self):
        return to_numpy(self.data.rect_z if self.data.rectangle else self.data.z)

    @property
    def constant(self):
        return to_numpy(self.data.constant)[0]

    @property
    def qdata(self):
        return self.data.qdat.numpy()

    def _device_query(self, points, operation, status=None):
        if points.dtype != wp.vec2d or points.ndim != 1 or points.device != self.device:
            raise ValueError("Expected a flat Warp vec2d array on the map device")
        if operation not in (0, 1, 2, 3) or (operation == 3 and not self.data.rectangle):
            raise ValueError("Invalid map query operation")
        if status is None:
            status = wp.empty(points.size if operation == 1 else 0, dtype=bool, device=self.device)
        result = wp.empty_like(points)
        if points.size:
            wp.launch(_query, points.size, inputs=[self.data, points, operation, result, status], device=self.device)
        return result

    def _query(self, points, operation, return_status=False):
        p = as_complex(points, self.device)
        status = wp.empty(p.size, dtype=bool, device=self.device) if return_status else None
        values = to_numpy(self._device_query(p, operation, status)).reshape(np.shape(points))
        return (values, status.numpy().reshape(values.shape)) if return_status else values

    def eval(self, zp):
        """Map canonical points to the polygon, returning NaN outside the domain."""
        return self._query(zp, 0)

    def evalinv(self, wp=None, *, return_status=False, points=None):
        """Return preimages and optionally the success mask. Nonconvergent points give NaN."""
        points = _binding_argument(wp, points, "wp", "points")
        return self._query(points, 1, return_status)

    def evaldiff(self, zp):
        """Return the complex derivative at each canonical point."""
        return self._query(zp, 2)

    def accuracy(self):
        """Estimate map accuracy by integrating between neighboring prevertices and across the strip."""
        if self._accuracy is None:
            result = wp.empty(1, dtype=wp.float64, device=self.device)
            wp.launch(_accuracy, 1, inputs=[self.data, result], device=self.device)
            self._accuracy = float(result.numpy()[0])
        return self._accuracy


class StripMap(_StripBase):
    """Map the unit-height strip onto a polygon with two one-based strip end indices."""

    def __init__(self, polygon, ends, tol=1e-8):
        self._construct(polygon, ends, tol, False)


class RectMap(_StripBase):
    """Map a rectangle onto a polygon with four cyclically ordered, one-based corner indices.

    Pass an existing map and a replacement polygon of the same size to
    continue a previous solve with its converged parameter vector.
    """

    def __init__(self, first=None, /, corners=None, tol=1e-8, *, polygon=None, oldmap=None):
        # The two overloads call the first positional argument polygon
        # and oldmap respectively. Keep the mixed call RectMap(m, polygon=p).
        if isinstance(first, RectMap):
            if oldmap is not None:
                raise TypeError("Multiple values for oldmap")
            oldmap = first
            if polygon is None:
                polygon, corners = corners, None
        elif first is not None:
            if polygon is not None:
                raise TypeError("Multiple values for polygon")
            polygon = first
        if not isinstance(polygon, Polygon):
            raise TypeError("Expected a polygon")
        if oldmap is not None:
            if not isinstance(oldmap, RectMap):
                raise TypeError("Expected a RectMap for oldmap")
            if corners is not None:
                raise TypeError("A continuation takes its corners from oldmap")
            if len(oldmap.polygon) != len(polygon):
                raise ValueError("Continuation requires the same number of vertices")
            corners, tol = tuple(i + 1 for i in oldmap.corners()), oldmap.tol
        elif corners is None:
            raise TypeError("Specify corners or oldmap")
        self._construct(polygon, corners, tol, True, oldmap)

    def corners(self):
        """Return the zero-based corner indices in the normalized polygon."""
        return tuple(int(i) for i in self.data.indices)

    @property
    def strip_length(self):
        return float(self.data.periods.numpy()[0, 0])

    def eval_raw(self, zp):
        """Evaluate the unguarded map, including at points just outside the rectangle."""
        return self._query(zp, 3)

    def vertex_deriv(self, zp, h=1e-4):
        """Return complex shape derivatives with respect to each real and imaginary vertex component.

        The two arrays have one row per query and one column per vertex.
        Each central difference uses two continuation solves.
        """
        if self.polygon.is_inf:
            raise ValueError("A vertex derivative requires a bounded polygon")
        if not np.isfinite(h) or h <= 0:
            raise ValueError("The finite difference step must be positive and finite")
        points = as_complex(zp, self.device)
        n = len(self.polygon)
        result = []
        for step in (h, 1j * h):
            matrix = wp.empty((points.size, n), dtype=wp.vec2d, device=self.device)
            for i in range(n):
                plus, minus = self.polygon.vertex.copy(), self.polygon.vertex.copy()
                plus[i] += step
                minus[i] -= step
                right = RectMap(self, Polygon(plus, device=self.device))._device_query(points, 3)
                left = RectMap(self, Polygon(minus, device=self.device))._device_query(points, 3)
                if points.size:
                    wp.launch(_central_difference, points.size, inputs=[right, left, h, i, matrix], device=self.device)
            result.append(to_numpy(matrix))
        return tuple(result)


def _rectangle_data(mapping):
    """Validate the rectangle parameters shared by inverse tables."""
    s = mapping.data if isinstance(mapping, RectMap) else mapping
    if getattr(s, "_cls", None) is not StripData:
        raise TypeError("Expected a RectMap or rectangle StripData")
    if not s.rectangle:
        raise ValueError("Expected a rectangle map")
    if s.w is None or s.w.ndim != 1 or s.w.size < 4:
        raise ValueError("Expected a polygon with at least four vertices")
    n = s.w.size
    if not 0 == s.indices[0] < s.indices[1] < s.indices[2] < s.indices[3] < n:
        raise ValueError("Expected four distinct rectangle corners in cyclic order starting at zero")
    if (
        any(a is None or a.device != s.w.device for a in (s.z, s.beta, s.rect_z, s.constant, s.periods, s.qdat))
        or any(a.shape != (n,) for a in (s.z, s.beta, s.rect_z))
        or s.constant.shape != (1,)
        or s.periods.shape != (1,)
        or s.qdat.ndim != 2
        or s.qdat.shape[0] == 0
        or s.qdat.shape[1] != 2 * (n + 1)
        or not 0 < s.tol < 1
    ):
        raise ValueError("Expected compatible rectangle parameters and quadrature data on one device")
    return s
