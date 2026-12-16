"""Unit disk, exterior and upper half-plane Schwarz–Christoffel maps."""

import math

import numpy as np
import warp as wp

from .broyden import nesolve
from .core import (
    EPS,
    PI,
    C,
    D,
    Polygon,
    _binding_argument,
    as_complex,
    cexp,
    cis,
    clog,
    conj,
    div,
    mul,
    scqdata,
    to_numpy,
)
from .fix import scfix

DISK = wp.constant(0)
HALF_PLANE = wp.constant(1)
EXTERIOR = wp.constant(2)


@wp.struct
class MapData:
    """Store a solved canonical map. Each prevertex z[i] maps to w[i]."""

    kind: int
    z: wp.array[C]
    w: wp.array[C]
    beta: wp.array[D]
    q: wp.array2d[D]
    c: wp.array[C]
    tol: D
    base: wp.array[C]
    image: wp.array[C]


@wp.func
def _arg(x: C):
    return wp.atan2(x[1], x[0])


@wp.func
def _product(m: MapData, x: C, singular: int):
    log_sum = C()
    n = m.q.shape[1] // 2 - 1
    for i in range(n):
        if m.beta[i] == D(0.0):
            continue
        term = x - m.z[i]
        if m.kind != HALF_PLANE:
            term = -div(term, m.z[i])
        piece = clog(term)
        if i == singular:
            piece[0] = D(0.0)
        log_sum += m.beta[i] * piece
    value = cexp(log_sum)
    if m.kind == EXTERIOR:
        value = div(value, mul(x, x))
    return value


@wp.func
def derivative(m: MapData, x: C):
    """Evaluate the complex derivative at a canonical point."""
    return mul(m.c[0], _product(m, x, -1))


@wp.func
def second_derivative(m: MapData, x: C):
    """Evaluate the second complex derivative at a regular point."""
    dlog = C()
    for i in range(m.q.shape[1] // 2 - 1):
        dlog += div(C(m.beta[i], D(0.0)), x - m.z[i])
    if m.kind == EXTERIOR:
        dlog -= div(C(D(2.0), D(0.0)), x)
    return mul(derivative(m, x), dlog)


@wp.func
def _step(m: MapData, start: C, stop: C, singular: int):
    radius2 = D(wp.inf)
    for i in range(m.q.shape[1] // 2 - 1):
        if i != singular:
            radius2 = wp.min(radius2, wp.length_sq(m.z[i] - start))
    return wp.min(D(1.0), D(2.0) * wp.sqrt(radius2 / wp.length_sq(stop - start)))


@wp.func(inline=False)
def quadrature(m: MapData, a: C, b: C, singular: int):
    """Integrate along a segment, using a zero-based singularity index or -1."""
    total = C()
    n = m.q.shape[1] // 2 - 1
    left = a
    s = singular
    for panel in range(128):
        if wp.length_sq(b - left) == D(0.0):
            return total
        f = _step(m, left, b, s)
        half = (b - left) * (D(0.5) * f)
        col = wp.where(s < 0, n, s)
        factor = D(1.0)
        if s >= 0:
            factor = wp.pow(wp.length(half), m.beta[s])
        subtotal = C()
        for j in range(m.q.shape[0]):
            x = left + half * (D(1.0) + m.q[j, col])
            subtotal += m.q[j, col + n + 1] * _product(m, x, s)
        total += mul(half, subtotal) * factor
        if f >= D(1.0):
            return total
        left += D(2.0) * half
        s = -1
    return C(D(wp.nan), D(wp.nan))


@wp.func(inline=False)
def dabsquad(m: MapData, a: C, b: C, singular: int):
    """Integrate the absolute disk derivative along the shorter circular arc."""
    total = D(0.0)
    n = m.z.shape[0]
    start = a
    angle = _arg(a)
    stop = angle + _arg(div(b, a))
    s = singular
    for panel in range(128):
        if angle == stop:
            return total
        f = _step(m, start, b, s)
        if f == D(0.0):
            return D(0.0)
        half = D(0.5) * f * (stop - angle)
        col = wp.where(s < 0, n, s)
        factor = wp.abs(half)
        if s >= 0:
            factor *= wp.pow(factor, m.beta[s])
        subtotal = D(0.0)
        for j in range(m.q.shape[0]):
            offset = half * (D(1.0) + m.q[j, col])
            x = cis(angle + offset)
            log_sum = D(0.0)
            for i in range(n):
                term = wp.length(x - m.z[i])
                if i == s:
                    term = wp.abs(D(2.0) * wp.sin(D(0.5) * offset) / offset)
                log_sum += m.beta[i] * wp.log(term)
            subtotal += wp.exp(log_sum) * m.q[j, n + 1 + col]
        total += factor * subtotal
        if f >= D(1.0):
            return total
        angle += D(2.0) * half
        start = cis(angle)
        s = -1
    return D(wp.nan)


@wp.func
def _arc_midpoint(a: C, b: C):
    angle = _arg(div(b, a))
    if angle < D(0.0):
        angle += D(2.0) * PI
    return mul(a, cis(angle * D(0.5)))


@wp.func
def _prevertices(m: MapData, y: wp.array[D]):
    n = m.z.shape[0]
    if m.kind == DISK and n == 3:
        m.z[0] = C(D(0.0), D(-1.0))
        m.z[1] = cis(-PI / D(4.0))
        m.z[2] = C(D(1.0), D(0.0))
        return
    if m.kind == EXTERIOR and n == 2:
        m.z[0] = C(D(-1.0), D(0.0))
        m.z[1] = C(D(1.0), D(0.0))
        return
    # Log ratios between consecutive gaps enforce increasing prevertices.
    gap = D(1.0)
    length = D(1.0)
    for i in range(y.shape[0]):
        gap *= wp.exp(-y[i])
        length += gap
    gap = D(1.0)
    distance = D(0.0)
    for i in range(y.shape[0]):
        distance += gap
        t = distance / length
        if m.kind == HALF_PLANE:
            m.z[i + 1] = C(D(2.0) * t - D(1.0), D(0.0))
        elif m.kind == DISK:
            m.z[i] = cis(PI * t)
        else:
            m.z[i] = cis(D(2.0) * PI * t)
        gap *= wp.exp(-y[i])
    if m.kind == HALF_PLANE:
        m.z[0] = C(D(-1.0), D(0.0))
        m.z[n - 2] = C(D(1.0), D(0.0))
        m.z[n - 1] = C(D(wp.inf), D(0.0))
    else:
        if m.kind == DISK:
            m.z[n - 3] = C(D(-1.0), D(0.0))
            m.z[n - 2] = C(D(0.0), D(-1.0))
        m.z[n - 1] = C(D(1.0), D(0.0))


@wp.func
def _edge_integral(m: MapData, i: int, j: int, mid: C):
    return quadrature(m, m.z[i], mid, i) - quadrature(m, m.z[j], mid, j)


@wp.func
def _residual(m: MapData, y: wp.array[D], out: wp.array[D]):
    _prevertices(m, y)
    n = m.z.shape[0]
    base = C()
    i = int(0)
    for j in range(1, n - 1):
        if not wp.isfinite(m.w[j]):
            continue
        mid = (m.z[i] + m.z[j]) * D(0.5)
        across = j > i + 1
        integral = C()
        if m.kind == HALF_PLANE:
            if across:
                mid[1] = D(0.5) * (m.z[j][0] - m.z[i][0])
            integral = _edge_integral(m, i, j, mid)
        elif across:
            integral = _edge_integral(m, i, j, C())
        elif i == 0 and m.kind == DISK:
            # Preserve phase for a complex constraint across an infinite vertex.
            integral = _edge_integral(m, i, j, mid)
        else:
            mid = _arc_midpoint(m.z[i], m.z[j])
            arc = dabsquad(m, m.z[i], mid, i) + dabsquad(m, m.z[j], mid, j)
            integral = C(arc, D(0.0))
        if i == 0:
            base = integral
        else:
            target = div(m.w[j] - m.w[i], m.w[1] - m.w[0])
            if across:
                difference = div(integral, base) - target
                out[i - 1] = difference[0]
                out[i] = difference[1]
            else:
                out[i - 1] = wp.length(integral) / wp.length(base) - wp.length(target)
        i = j
    if m.kind == EXTERIOR:
        residue = C()
        for k in range(n):
            residue -= m.beta[k] * conj(m.z[k])
        out[n - 3] = residue[0] / base[0]
        out[n - 2] = residue[1] / base[0]


@wp.kernel(enable_backward=False)
def _finish(m: MapData, y: wp.array[D]):
    _prevertices(m, y)
    mid = (m.z[0] + m.z[1]) * D(0.5)
    if m.kind == EXTERIOR:
        mid = _arc_midpoint(m.z[0], m.z[1])
    m.c[0] = div(m.w[1] - m.w[0], _edge_integral(m, 0, 1, mid))


@wp.kernel(enable_backward=False)
def _accuracy(m: MapData, error: wp.array[D]):
    i = wp.tid()
    n = m.z.shape[0]
    if not wp.isfinite(m.w[i]):
        return
    j = (i + 1) % n
    for k in range(n):
        if wp.isfinite(m.w[j]):
            break
        j = (j + 1) % n
    mid = C()
    if m.kind == HALF_PLANE:
        if j >= n - 1 or i >= j:
            return
        mid = (m.z[i] + m.z[j]) * D(0.5)
        mid[1] = (m.z[j][0] - m.z[i][0]) * D(0.5)
    elif m.kind == EXTERIOR:
        mid = _arc_midpoint(m.z[i], m.z[j])
    error[i] = wp.length(mul(m.c[0], _edge_integral(m, i, j, mid)) - (m.w[j] - m.w[i]))


@wp.func
def _nearest(v: wp.array[C], p: C):
    best = D(wp.inf)
    index = int(0)
    for j in range(v.shape[0]):
        distance = wp.length_sq(p - v[j])
        if distance < best:
            index = j
            best = distance
    return index


@wp.func(inline=False)
def forward_map(m: MapData, x: C):
    """Map one canonical point to the polygon, returning NaN outside the domain."""
    if m.kind == HALF_PLANE:
        if x[1] <= -EPS:
            return C(D(wp.nan), D(wp.nan))
    elif wp.length(x) > D(1.0) + EPS:
        return C(D(wp.nan), D(wp.nan))
    return forward_raw(m, x)


@wp.func(inline=False)
def forward_raw(m: MapData, x: C):
    """Evaluate the SC integral without a domain check."""
    if m.kind == HALF_PLANE:
        if wp.isinf(x):
            return m.w[m.z.shape[0] - 1]
    else:
        if m.kind == EXTERIOR and wp.length(x) < m.tol:
            return C(D(wp.inf), D(0.0))
    i = _nearest(m.z, x)
    if wp.length(m.z[i] - x) < m.tol:
        return m.w[i]
    if not wp.isfinite(m.w[i]):
        mid = C()
        if m.kind == HALF_PLANE:
            i += wp.where(x[0] < m.z[i][0], -1, 1)
            mid = D(0.5) * (m.z[i] + x)
        else:
            i = 0
        return m.w[i] + mul(m.c[0], quadrature(m, m.z[i], mid, i) - quadrature(m, x, mid, -1))
    if m.kind == EXTERIOR:
        # Near the pole, integrate in panels no longer than twice the
        # target radius. Bound the number of panels for tiny nonzero x.
        a = m.z[i]
        result = m.w[i]
        s = i
        for panel in range(128):
            step = wp.max(D(2.0) * wp.length(x), wp.length(a) * D(0.5))
            if wp.length(x - a) <= step:
                return result + mul(m.c[0], quadrature(m, a, x, s))
            b = a + step * wp.normalize(x - a)
            result += mul(m.c[0], quadrature(m, a, b, s))
            a = b
            s = -1
        return C(D(wp.nan), D(wp.nan))
    return m.w[i] + mul(m.c[0], quadrature(m, m.z[i], x, i))


@wp.func(inline=False)
def _velocity(m: MapData, x: C, scale: C):
    return div(scale, derivative(m, x))


@wp.func(inline=False)
def _continue(m: MapData, initial: C, scale: C):
    # Dormand-Prince 5(4), following the straight segment in the image.
    y = initial
    t = D(0.0)
    h = D(0.1)
    for step in range(256):
        h = wp.min(h, D(1.0) - t)
        a = _velocity(m, y, scale) * h
        b = _velocity(m, y + a / D(5.0), scale) * h
        c = _velocity(m, y + (D(3.0) * a + D(9.0) * b) / D(40.0), scale) * h
        d = _velocity(m, y + (D(44.0) * a - D(168.0) * b + D(160.0) * c) / D(45.0), scale) * h
        e = _velocity(m, y + (D(19372.0) * a - D(76080.0) * b + D(64448.0) * c - D(1908.0) * d) / D(6561.0), scale) * h
        f = (
            _velocity(
                m,
                y
                + D(9017.0) / D(3168.0) * a
                - D(355.0) / D(33.0) * b
                + D(46732.0) / D(5247.0) * c
                + D(49.0) / D(176.0) * d
                - D(5103.0) / D(18656.0) * e,
                scale,
            )
            * h
        )
        next_y = (
            y
            + D(35.0) / D(384.0) * a
            + D(500.0) / D(1113.0) * c
            + D(125.0) / D(192.0) * d
            - D(2187.0) / D(6784.0) * e
            + D(11.0) / D(84.0) * f
        )
        g = _velocity(m, next_y, scale) * h
        low = (
            y
            + D(5179.0) / D(57600.0) * a
            + D(7571.0) / D(16695.0) * c
            + D(393.0) / D(640.0) * d
            - D(92097.0) / D(339200.0) * e
            + D(187.0) / D(2100.0) * f
            + g / D(40.0)
        )
        err = D(0.0)
        for i in range(2):
            err = wp.max(
                err, D(1000.0) * wp.abs(next_y[i] - low[i]) / (D(1.0) + wp.max(wp.abs(next_y[i]), wp.abs(y[i])))
            )
        if not wp.isfinite(next_y) or not wp.isfinite(low):
            h *= D(0.2)
            continue
        if err <= D(1.0):
            y = next_y
            t += h
            if t >= D(1.0):
                break
        h *= wp.clamp(D(0.9) * wp.pow(wp.max(err, D(1.0e-16)), D(-0.2)), D(0.2), D(5.0))
    if m.kind != HALF_PLANE and wp.length_sq(y) > D(1.0):
        y = wp.normalize(y)
    return y


@wp.func
def _boundary_point(m: MapData, i: int, factor: D):
    a = _arg(m.z[i])
    if a <= D(0.0):
        a += D(2.0) * PI
    b = _arg(m.z[(i + 1) % m.z.shape[0]])
    if b <= a:
        b += D(2.0) * PI
    if b <= a:
        b += D(2.0) * PI
    return cis(factor * a + (D(1.0) - factor) * b)


@wp.func
def _cross(a: C, b: C):
    return a[0] * b[1] - a[1] * b[0]


@wp.func(inline=False)
def _seed(m: MapData, target: C):
    n = m.w.shape[0]
    best = D(wp.inf)
    start = C()
    value = C()
    chosen = int(0)
    direction = _arg(m.w[1] - m.w[0])
    for j in range(n):
        if j > 0:
            direction -= PI * m.beta[j]
        z = C()
        w = C()
        if m.base.shape[0] == n:
            z = m.base[j]
            w = m.image[j]
        else:
            z = _boundary_point(m, j, D(0.5))
            w = forward_raw(m, z)
        tangent = cis(direction)
        w = m.w[j] + wp.dot(w - m.w[j], tangent) * tangent
        dist = wp.length_sq(target - w)
        if dist < best:
            start = z
            value = w
            chosen = j
            best = dist
    # If the path intersects another side, try a different edge and a
    # non-midpoint anchor, as in findz0. Keep each point independent.
    for attempt in range(2 * n):
        visible = bool(True)
        direction = _arg(m.w[1] - m.w[0])
        for k in range(n):
            if k > 0:
                direction -= PI * m.beta[k]
            if k == chosen:
                continue
            ray = cis(direction)
            path = value - target
            det = _cross(ray, path)
            if wp.abs(det) < EPS:
                continue
            diff = value - m.w[k]
            along = _cross(diff, path) / det
            fraction = _cross(ray, diff) / det
            if along >= D(0.0) and along <= wp.length(m.w[(k + 1) % n] - m.w[k]):
                if fraction > D(1000.0) * m.tol and fraction < D(1.0) - D(1000.0) * m.tol:
                    visible = False
                    break
        if visible:
            break
        chosen = (chosen + 1) % n
        # The first draw from the reference implementation's seeded MT19937.
        factor = wp.frac(D(0.8901547132827379) + D(attempt) * D(0.6180339887498948))
        start = _boundary_point(m, chosen, factor)
        direction = _arg(m.w[1] - m.w[0])
        for k in range(1, chosen + 1):
            direction -= PI * m.beta[k]
        tangent = cis(direction)
        value = m.w[chosen] + wp.dot(forward_raw(m, start) - m.w[chosen], tangent) * tangent
    return _continue(m, start, target - value)


@wp.kernel(enable_backward=False)
def _seeds(m: MapData):
    i = wp.tid()
    z = _boundary_point(m, i, D(0.5))
    m.base[i] = z
    m.image[i] = forward_raw(m, z)


@wp.func(inline=False)
def inverse_from(m: MapData, target: C, initial: C):
    """Refine one initial preimage with Newton iteration and report convergence.

    Discard the returned iterate on failure, even when it is finite.
    Use inverse_map to try the map's standard initialization and restarts.
    """
    x = initial
    tol = wp.max(D(5.0e-14), m.tol * D(0.01)) * wp.max(wp.length(m.c[0]), D(1.0e-12))
    for iteration in range(40):
        residual = target - forward_raw(m, x)
        if wp.length_sq(residual) == D(0.0):
            return x, True
        delta = div(residual, derivative(m, x))
        # As in the toolbox, take the final Newton correction even when
        # the current residual already satisfies the stopping criterion.
        if wp.length(residual) <= tol:
            corrected = x + delta
            if wp.isfinite(corrected):
                if m.kind == EXTERIOR or (m.kind == HALF_PLANE and corrected[1] >= D(0.0)):
                    return corrected, True
                if m.kind == DISK and wp.length_sq(corrected) <= D(1.0):
                    return corrected, True
            return x, True
        if not wp.isfinite(delta):
            break
        trial = x + delta
        for k in range(32):
            if m.kind == EXTERIOR:
                break
            if m.kind == HALF_PLANE:
                if trial[1] >= D(0.0):
                    break
            elif wp.length_sq(trial) <= D(1.0):
                break
            delta *= D(0.5)
            trial = x + delta
        if wp.length_sq(delta) < EPS * EPS:
            break
        x = trial
    return x, False


@wp.func(inline=False)
def inverse_map(m: MapData, target: C):
    """Invert one point directly and return its preimage and convergence flag.

    Disk maps support convex and nonconvex targets. No accelerator or
    per-point workspace is required. Check the solve flag before using a
    batch map. A failed inverse returns (NaN, False).
    """
    if wp.isinf(target) and m.kind == EXTERIOR:
        return C(), True
    if not wp.isfinite(target):
        return C(D(wp.nan), D(wp.nan)), False
    i = _nearest(m.w, target)
    if wp.length(target - m.w[i]) <= EPS * wp.length(m.c[0]):
        return m.z[i], True
    initial = C()
    if m.kind == HALF_PLANE:
        initial = C(D(0.0), D(1.0))
    elif m.kind == EXTERIOR:
        initial = _seed(m, target)
    x, ok = inverse_from(m, target, initial)
    if ok:
        return x, True
    # When crowding defeats the central seed, restart near the closest
    # boundary vertex and then the two adjacent prevertices.
    n = m.w.shape[0]
    for k in range(3):
        j = (i + n + wp.where(k == 2, -1, k)) % n
        a = m.z[j]
        b = m.z[(j + 1) % n]
        c = m.z[(j + n - 1) % n]
        scale = wp.min(wp.length(b - a), wp.length(c - a)) * D(0.25)
        if m.kind == HALF_PLANE:
            if not wp.isfinite(a):
                initial = C(D(0.0), D(4.0))
            else:
                initial = a + C(D(0.0), scale)
        else:
            initial = a * (D(1.0) - scale)
        x, ok = inverse_from(m, target, initial)
        if ok:
            return x, True
    return C(D(wp.nan), D(wp.nan)), False


@wp.kernel(enable_backward=False)
def _query(m: MapData, points: wp.array[C], mode: int, out: wp.array[C], ok: wp.array[bool]):
    i = wp.tid()
    if mode == 3:
        out[i] = forward_raw(m, points[i])
    elif mode == 0:
        out[i] = forward_map(m, points[i])
    elif mode == 2:
        out[i] = derivative(m, points[i])
    else:
        p, valid = inverse_map(m, points[i])
        out[i] = p
        ok[i] = valid


class _CanonicalMap:
    def __init__(self, polygon, tol=1.0e-8):
        if not 0 < tol < 1:
            raise ValueError("Tolerance must lie between zero and one")
        device = polygon.device
        self.device = device
        w, b = polygon.vertex, polygon.angle - 1
        if self.kind == EXTERIOR:
            w, b = w[::-1], -b[::-1]
            if polygon.is_inf:
                raise ValueError("Exterior maps require finite vertices")
        w, b, _ = scfix(("d", "hp", "de")[self.kind], w, b, device=device)
        if np.any(w == np.roll(w, 1)) or np.any(np.isinf(w) & np.isinf(np.roll(w, 1))):
            raise ValueError("Consecutive vertices must be distinct and cannot both be infinite")
        if np.any(np.isfinite(w) & (b <= -1)):
            raise ValueError("Each finite vertex needs a positive domain angle")
        self.polygon = Polygon(w[::-1], 1 - b[::-1], device) if self.kind == EXTERIOR else Polygon(w, 1 + b, device)
        n = len(w)
        order = max(4, math.ceil(-math.log10(tol)))
        m = MapData()
        m.kind = self.kind
        m.w = as_complex(w, device)
        m.beta = wp.array(b, dtype=D, device=device)
        m.z = wp.empty(n, dtype=C, device=device)
        m.q = scqdata(b[:-1] if self.kind == HALF_PLANE else b, order, device)
        m.c = wp.empty(1, dtype=C, device=device)
        m.tol = 10.0**-order
        y = wp.zeros((n - 1 if n > 2 else 0) if self.kind == EXTERIOR else n - 3, dtype=D, device=device)
        nesolve(_residual, m, y, tol=tol, digits=order, step_tol=min(tol * 0.1, np.finfo(float).eps ** (2 / 3)))
        wp.launch(_finish, 1, inputs=[m, y], device=device)
        if self.kind == EXTERIOR:
            m.base = wp.empty(n, dtype=C, device=device)
            m.image = wp.empty_like(m.base)
            wp.launch(_seeds, n, inputs=[m], device=device)
        else:
            m.base = wp.empty(0, dtype=C, device=device)
            m.image = wp.empty(0, dtype=C, device=device)
        self.data = m
        self._parameters = y
        self._error = None
        if not np.isfinite(self.constant) or self.constant == 0:
            raise ArithmeticError("Degenerate prevertices in parameter solve")

    @property
    def prevertex(self):
        return to_numpy(self.data.z)

    @property
    def constant(self):
        return to_numpy(self.data.c)[0]

    @property
    def qdata(self):
        return self.data.q.numpy()

    def accuracy(self):
        """Estimate the largest edge displacement error by independent quadrature."""
        if self._error is None:
            device = self.data.z.device
            error = wp.zeros(self.data.z.size, dtype=D, device=device)
            wp.launch(_accuracy, error.size, inputs=[self.data, error], device=device)
            self._error = float(error.numpy().max())
        return self._error

    def _device_query(self, points, operation):
        if points.dtype != C or points.ndim != 1 or points.device != self.data.z.device:
            raise ValueError("Expected a flat Warp vec2d array on the map device")
        if operation not in (0, 1, 2):
            raise ValueError("Unknown query operation")
        out = wp.empty_like(points)
        ok = wp.empty(points.size if operation == 1 else 0, dtype=bool, device=points.device)
        if points.size:
            wp.launch(_query, points.size, inputs=[self.data, points, operation, out, ok], device=points.device)
        return out

    def _eval(self, points, mode):
        device = self.data.z.device
        x = as_complex(points, device)
        out = wp.empty_like(x)
        ok = wp.empty(x.size if mode == 1 else 0, dtype=bool, device=device)
        if x.size:
            wp.launch(_query, x.size, inputs=[self.data, x, mode, out, ok], device=device)
        values = to_numpy(out).reshape(np.shape(points))
        return (values, ok.numpy().reshape(values.shape)) if mode == 1 else values

    def eval(self, zp):
        """Evaluate canonical points, returning NaN for points outside the domain."""
        return self._eval(zp, 0)

    def evaldiff(self, zp):
        """Return the complex derivative of the forward map."""
        return self._eval(zp, 2)

    def evalinv(self, wp=None, *, return_status=False, points=None):
        """Return preimages and optionally the per-point success mask. Failures give NaN."""
        points = _binding_argument(wp, points, "wp", "points")
        values, ok = self._eval(points, 1)
        return (values, ok) if return_status else values


class DiskMap(_CanonicalMap):
    """Map the unit disk onto a convex or nonconvex polygon interior.

    Use evalinv for direct inversion or pass data to inverse_map in a
    kernel. DiskSeries and DiskInverseTable are optional accelerators for
    bounded convex polygons. Constructing either leaves evalinv unchanged.
    """

    kind = DISK


class HplMap(_CanonicalMap):
    """Map the upper half-plane onto a polygon interior."""

    kind = HALF_PLANE


class ExterMap(_CanonicalMap):
    """Map the punctured unit disk onto a polygon exterior."""

    kind = EXTERIOR
