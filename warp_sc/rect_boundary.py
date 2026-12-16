"""Invert points on straight polygon edges and evaluate the inverse area scale."""

import operator

import warp as wp

from .core import EPS, PI, C, D
from .strip import StripData, _boundary_log_magnitude, _corner_argument, _near_corner, _rect_argument, _rectangle_data


@wp.struct
class RectBoundaryData:
    """Store speed and arclength series for each half of each rectangle edge."""

    mapping: StripData
    coefficients: wp.array2d[C]
    lengths: wp.array[D]
    valid: wp.array[bool]


@wp.func
def _half_edge(s: StripData, panel: int):
    edge = panel // 2
    end = (edge + 1) % s.w.shape[0]
    anchor = wp.where(panel % 2 == 0, edge, end)
    other = wp.where(panel % 2 == 0, end, edge)
    # The local map behaves like displacement^alpha at this endpoint.
    alpha = D(1) + s.beta[anchor]
    for k in range(4):
        if anchor == s.indices[k]:
            alpha *= D(2)
    return anchor, (s.rect_z[other] - s.rect_z[anchor]) * D(0.5), alpha


@wp.kernel(enable_backward=False)
def _sample_kernel(table: RectBoundaryData, speed: wp.array2d[D]):
    panel, j, lane = wp.tid()
    s = table.mapping
    if not wp.isfinite(s.constant[0]) or not wp.isfinite(s.periods[0]):
        if lane == 0:
            speed[panel, j] = D(wp.nan)
        return
    anchor, step, alpha = _half_edge(s, panel)
    t = D(0.5) + D(0.5) * wp.cos(PI * (D(j) + D(0.5)) / D(speed.shape[1]))
    z = s.rect_z[anchor] + step * t
    origin = C()
    if _near_corner(s, z) == anchor:
        origin = s.z[anchor]
        arg, jac = _corner_argument(s, anchor, step * t)
    else:
        arg, jac = _rect_argument(s, z)
    # On a boundary the strip factors have magnitude |sinh| on the
    # same side and cosh on the other. Only their magnitudes affect speed.
    upper = origin[1] + arg[1] > D(0.5)
    partial = D(0)
    for i in range(lane, s.w.shape[0], wp.block_dim()):
        if s.beta[i] != D(0):
            x = D(0.5) * PI * wp.abs(arg[0] - (s.z[i][0] - origin[0]))
            partial += s.beta[i] * _boundary_log_magnitude(x, upper == (s.z[i][1] > D(0.5)))
    exponent = wp.tile_sum(wp.tile(partial))[0]
    if lane == 0:
        # Remove the endpoint power before polynomial interpolation.
        factor = wp.length(step) * wp.length(s.constant[0]) * wp.length(jac)
        speed[panel, j] = factor * wp.exp(exponent + (D(1) - alpha) * wp.log(t))


@wp.kernel(enable_backward=False)
def _transform_kernel(table: RectBoundaryData, speed: wp.array2d[D]):
    panel, k = wp.tid()
    order = speed.shape[1]
    coefficient = D(0)
    for j in range(order):
        coefficient += speed[panel, j] * wp.cos(PI * D(k) * (D(j) + D(0.5)) / D(order))
    table.coefficients[panel, k] = C(D(0), coefficient * wp.where(k == 0, D(1), D(2)) / D(order))


@wp.kernel(enable_backward=False)
def _integrate_kernel(table: RectBoundaryData, speed: wp.array2d[D], invalid: wp.array[int]):
    panel = wp.tid()
    order = table.coefficients.shape[1]
    _a, _step, alpha = _half_edge(table.mapping, panel)
    # Speed = t^(alpha-1) G(t). Write its integral as t^alpha H(t).
    # Back-substitute alpha H + t H' = G in the T_k(2t-1) basis.
    tail = D(0)
    length = D(0)
    high = D(0)
    start = D(0)
    end = D(0)
    minimum = D(wp.inf)
    for k in range(order - 1, -1, -1):
        g = table.coefficients[panel, k][1]
        minimum = wp.min(minimum, speed[panel, k])
        start += wp.where(k % 2 == 0, g, -g)
        end += g
        if k >= order - 3:
            high += wp.abs(g)
        h = (g - wp.where(k == 0, tail, D(2) * tail)) / (alpha + D(k))
        table.coefficients[panel, k] = C(h, g)
        tail += D(k) * h
        length += h
    table.lengths[panel] = length
    minimum = wp.min(minimum, wp.min(start, end))
    if not wp.isfinite(length) or length <= D(0) or minimum <= D(0) or high > D(1e-7) * minimum:
        wp.atomic_max(invalid, 0, 1)


@wp.kernel(enable_backward=False)
def _check_kernel(table: RectBoundaryData, invalid: wp.array[int]):
    i = wp.tid()
    w = table.mapping.w
    edge = wp.length(w[(i + 1) % w.shape[0]] - w[i])
    length = table.lengths[2 * i] + table.lengths[2 * i + 1]
    if not wp.isfinite(edge) or edge <= D(0) or wp.abs(length - edge) > D(1e-7) * edge:
        wp.atomic_max(invalid, 0, 1)


@wp.kernel(enable_backward=False)
def _finish_kernel(table: RectBoundaryData, invalid: wp.array[int]):
    table.valid[0] = invalid[0] == 0


@wp.func
def _evaluate(table: RectBoundaryData, panel: int, t: D):
    # Evaluate the integral and its derivative with the same Clenshaw recurrence.
    first = C()
    second = C()
    u = D(2) * t - D(1)
    for k in range(table.coefficients.shape[1] - 1, 0, -1):
        current = table.coefficients[panel, k] + first * (D(2) * u) - second
        second = first
        first = current
    return table.coefficients[panel, 0] + first * u - second


@wp.func
def _invert_edge(table: RectBoundaryData, edge: int, forward: D, backward: D):
    s = table.mapping
    panel = 2 * edge
    left = table.lengths[panel]
    right = table.lengths[panel + 1]
    distance = forward * (left + right)
    if distance > left:
        panel += 1
        distance = backward * (left + right)
    anchor, step, alpha = _half_edge(s, panel)
    a = s.rect_z[anchor]
    # Solve in the regular coordinate r=t^alpha. Then d(length)/dr=G/alpha.
    r = distance / table.lengths[panel]
    lo = D(0)
    hi = D(1)
    for _ in range(32):
        t = wp.pow(r, D(1) / alpha)
        pair = _evaluate(table, panel, t)
        residual = r * pair[0] - distance
        if not wp.isfinite(pair) or pair[1] <= D(0):
            break
        if wp.abs(residual) <= D(1e-12) * distance:
            z = a + step * t
            inverse_speed = wp.length(step) * t / (r * pair[1])
            determinant = inverse_speed * inverse_speed
            if wp.isfinite(z) and wp.length_sq(z - a) > D(0) and wp.isfinite(determinant) and determinant > D(0):
                return z, determinant, True
            break
        if residual > D(0):
            hi = r
        else:
            lo = r
        r -= alpha * residual / pair[1]
        if r <= lo or r >= hi:
            r = (lo + hi) * D(0.5)
    return C(D(wp.nan)), D(wp.nan), False


@wp.func
def rect_boundary_inverse(table: RectBoundaryData, point: C):
    """Return an edge point's rectangle preimage, inverse Jacobian determinant and success flag.

    Supply a point in the relative interior of one straight polygon edge.
    The perpendicular tolerance is 32 FP64 epsilons times the larger of
    the edge length and endpoint norms, capped at 1e-11 of the edge length.
    Vertices, off-boundary points, invalid tables and failed inversions
    return NaNs and False. This FP64 approximation is forward only.
    """
    if table.valid[0] and wp.isfinite(point):
        w = table.mapping.w
        for i in range(w.shape[0]):
            a = w[i]
            b = w[(i + 1) % w.shape[0]]
            delta = b - a
            offset = point - a
            forward = wp.dot(offset, delta)
            backward = wp.dot(b - point, delta)
            norm2 = wp.length_sq(delta)
            if forward > D(0) and backward > D(0):
                cross = delta[0] * offset[1] - delta[1] * offset[0]
                scale = wp.max(norm2, wp.max(wp.length_sq(a), wp.length_sq(b)))
                tol2 = wp.min(D(1024) * EPS * EPS * scale, D(1e-22) * norm2)
                if cross * cross <= norm2 * tol2:
                    return _invert_edge(table, i, forward / norm2, backward / norm2)
    return C(D(wp.nan)), D(wp.nan), False


class RectBoundary:
    """Prepare repeated edge-interior queries on a bounded rectangle map.

    Args:
        mapping: A RectMap or rectangle StripData from a successful solve.
        order: Chebyshev coefficients per half-edge. Increase for closely
            spaced prevertices or large variations in edge speed.
        initialize: Build immediately and check the result on the host.
            Set False before solving or capturing a CUDA graph.
    """

    def __init__(self, mapping, order=32, *, initialize=True):
        s = _rectangle_data(mapping)
        n = s.w.size
        order = operator.index(order)
        if order < 8 or 2 * n * order >= 2**31:
            raise ValueError("Expected order >= 8 and fewer than 2**31 samples")
        self.device = s.w.device
        self.data = RectBoundaryData()
        self.data.mapping = s
        self.data.coefficients = wp.empty((2 * n, order), dtype=C, device=self.device)
        self.data.lengths = wp.empty(2 * n, dtype=D, device=self.device)
        self.data.valid = wp.zeros(1, dtype=bool, device=self.device)
        self._speed = wp.empty((2 * n, order), dtype=D, device=self.device)
        self._invalid = wp.empty(1, dtype=int, device=self.device)
        if initialize and not self.refresh().numpy()[0]:
            raise ValueError("Boundary table needs a solved finite map and sufficiently high order")

    def refresh(self):
        """Rebuild the series after a solve and return a one-element device validity flag."""
        self._invalid.zero_()
        wp.launch_tiled(
            _sample_kernel, dim=self._speed.shape, inputs=[self.data, self._speed], block_dim=32, device=self.device
        )
        wp.launch(_transform_kernel, self._speed.shape, [self.data, self._speed], device=self.device)
        wp.launch(
            _integrate_kernel, self.data.lengths.size, [self.data, self._speed, self._invalid], device=self.device
        )
        wp.launch(_check_kernel, self.data.mapping.w.size, [self.data, self._invalid], device=self.device)
        wp.launch(_finish_kernel, 1, [self.data, self._invalid], device=self.device)
        return self.data.valid
