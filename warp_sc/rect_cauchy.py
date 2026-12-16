"""Barycentric Cauchy quadrature for many inverses of one solved rectangle map."""

import operator

import warp as wp

from .core import C, D, conj, div, jacobi_column, mul
from .strip import (
    RectMap,
    StripData,
    _corner_map,
    _near_corner,
    _newton,
    _rect_argument,
    _stquad_rows,
    rect_inverse,
    strip_derivative,
)

_SAMPLES_PER_BLOCK = 4


@wp.struct
class RectCauchyData:
    """Bind a solved map to rectangle samples, polygon images and oriented boundary weights."""

    mapping: StripData
    z: wp.array[C]
    w: wp.array[C]
    weights: wp.array[C]
    valid: wp.array[bool]


@wp.func
def _grading(s: StripData, i: int):
    # On a half-edge parameterized by t^p, dw/dt scales as t^(p*a-1),
    # where a is the polygon angle divided by the source angle.
    angle = s.beta[i] + D(1)
    for k in range(4):
        if i == s.indices[k]:
            # The source angle is pi/2. Cluster samples more tightly
            # at acute target corners, where the forward speed diverges.
            power = wp.where(angle < D(0.5), D(3), D(2))
            return D(2) * angle, power
    return angle, D(2)


@wp.kernel(enable_backward=False)
def _exponents_kernel(s: StripData, exponents: wp.array[D], invalid: wp.array[int]):
    i = wp.tid()
    angle, power = _grading(s, i)
    exponents[i] = power * angle - D(1)
    if (
        not wp.isfinite(s.constant[0])
        or s.constant[0] == C()
        or not wp.isfinite(s.periods[0])
        or not wp.isfinite(s.w[i])
        or not wp.isfinite(s.z[i])
        or not wp.isfinite(s.rect_z[i])
        or not wp.isfinite(angle)
        or angle <= D(0)
        or s.w[i] == s.w[(i + 1) % s.w.shape[0]]
    ):
        wp.atomic_max(invalid, 0, 1)


@wp.kernel(enable_backward=False)
def _rules_kernel(exponents: wp.array[D], rules: wp.array2d[D], work: wp.array2d[D], invalid: wp.array[int]):
    if invalid[0] == 0:
        jacobi_column(wp.tid(), D(0), exponents, D(0), rules, work)


@wp.kernel(enable_backward=False)
def _samples_kernel(table: RectCauchyData, exponents: wp.array[D], rules: wp.array2d[D], invalid: wp.array[int]):
    # Eight lanes share a sample on CUDA. Keep the last group in the
    # reduction even if there are fewer than four samples left.
    block, lane = wp.tid()
    width = wp.max(1, wp.block_dim() // _SAMPLES_PER_BLOCK)
    row = lane % width
    sample = block * (wp.block_dim() // width) + lane // width
    q = wp.min(sample, table.z.shape[0] - 1)
    write = row == 0 and sample == q
    if invalid[0] != 0:
        if write:
            table.w[q] = C(D(wp.nan))
        return
    order = rules.shape[0]
    s = table.mapping
    n = s.w.shape[0]
    i = q // (2 * order)
    j = (i + 1) % n
    edge = s.rect_z[j] - s.rect_z[i]
    start = i
    direction = D(1)
    if q % (2 * order) >= order:
        start = j
        direction = D(-1)
    t = (D(1) + rules[q % order, start]) * D(0.5)
    _angle, power = _grading(s, start)
    scale = wp.where(power == D(3), t * t, t)
    displacement = edge * (direction * D(0.5) * t * scale)
    z = s.rect_z[start] + displacement
    if write:
        table.z[q] = z
    weight = rules[q % order, n + start] * (D(0.25) * power * scale) / wp.pow(D(2) * t, exponents[start])
    base = C()
    partial = C()
    if _near_corner(s, z) == start:
        if write:
            value, derivative = _corner_map(s, start, displacement)
            base = value
            table.weights[q] = mul(edge, derivative) * weight
    else:
        arg, jac = _rect_argument(s, z)
        # The table only accepts finite vertices. The nearest one in
        # strip coordinates can be on the opposite edge of a thin waist.
        best = D(wp.inf)
        anchor = wp.int32(0)
        for k in range(n):
            distance = wp.length_sq(arg - s.z[k])
            if distance < best:
                best = distance
                anchor = k
        partial = _stquad_rows(s, s.z[anchor], arg, anchor, False, row, width)
        if write:
            base = s.w[anchor]
            table.weights[q] = mul(edge, mul(jac, strip_derivative(s, arg))) * weight

    # All groups participate, including zero integrals from local
    # corner evaluations. Sum only the lanes belonging to this sample.
    re = wp.tile(partial[0])
    im = wp.tile(partial[1])
    integral = C()
    for k in range(width):
        integral += C(re[lane - row + k], im[lane - row + k])
    if write:
        table.w[q] = base + mul(s.constant[0], integral)


@wp.kernel(enable_backward=False)
def _normalize_kernel(table: RectCauchyData, invalid: wp.array[int]):
    i = wp.tid()
    s = table.mapping
    n = s.w.shape[0]
    count = table.z.shape[0] // n
    edge = s.w[(i + 1) % n] - s.w[i]
    total = C()
    for k in range(i * count, (i + 1) * count):
        if not wp.isfinite(table.w[k]) or not wp.isfinite(table.z[k]):
            wp.atomic_max(invalid, 0, 1)
            return
        total += table.weights[k]
    # Integrating dw on a straight side must give the side vector.
    # Reject grossly underresolved edges before normalizing roundoff.
    if not wp.isfinite(total) or wp.length_sq(total) == D(0) or wp.length(total - edge) > D(0.01) * wp.length(edge):
        wp.atomic_max(invalid, 0, 1)
        return
    factor = div(edge, total)
    for k in range(i * count, (i + 1) * count):
        table.weights[k] = mul(factor, table.weights[k])


@wp.kernel(enable_backward=False)
def _finish_kernel(table: RectCauchyData, invalid: wp.array[int]):
    table.valid[0] = invalid[0] == 0


@wp.func
def _estimate(table: RectCauchyData, point: C):
    nan = C(D(wp.nan))
    if not table.valid[0] or not wp.isfinite(point):
        return nan, False
    w = table.mapping.w
    # A horizontal ray crosses an odd number of edges in the interior.
    # Use half-open y intervals so shared vertices are counted only once.
    inside = bool(False)  # noqa: UP018 - mutable loop variable in Warp
    a = w[w.shape[0] - 1] - point
    for i in range(w.shape[0]):
        b = w[i] - point
        if b == C():
            return table.mapping.rect_z[i], True
        cross = a[0] * b[1] - a[1] * b[0]
        if cross == D(0) and wp.dot(a, b) < D(0):
            return nan, False
        if ((a[1] > D(0)) != (b[1] > D(0))) and ((cross > D(0)) == (b[1] > a[1])):
            inside = not inside
        a = b
    if not inside:
        return nan, False

    # Divide the Cauchy integrals for f^{-1} and 1. The common pole
    # cancels, even when the query is much closer to an edge than the
    # node spacing. All lanes traverse the same boundary samples.
    numerator = C()
    denominator = C()
    for i in range(table.z.shape[0]):
        delta = table.w[i] - point
        term = mul(table.weights[i], conj(delta)) * (D(1) / wp.length_sq(delta))
        numerator += mul(table.z[i], term)
        denominator += term
    return div(numerator, denominator), True


@wp.func
def _in_rectangle(s: StripData, z: C):
    periods = s.periods[0]
    return wp.isfinite(z) and wp.abs(z[0]) <= periods[1] and z[1] >= D(0) and z[1] <= periods[2]


@wp.func
def rect_cauchy_inverse(table: RectCauchyData, point: C):
    """Approximate an interior polygon point's preimage in the rectangle.

    Return a point and a validity flag. True indicates a finite in-range
    estimate, without a per-point error guarantee. Exact vertices use their
    known prevertices. For other boundary points use rect_inverse.
    Use rect_cauchy_refined for a forward residual check.
    """
    z, inside = _estimate(table, point)
    if inside and _in_rectangle(table.mapping, z):
        return z, True
    return C(D(wp.nan)), False


@wp.func(inline=False)
def rect_cauchy_refined(table: RectCauchyData, point: C):
    """Refine an interior point's Cauchy estimate to the direct inverse tolerance.

    Return a rectangle point and a convergence flag. Retry the direct
    solver if the estimate is unusable or its Newton iteration stalls.
    An invalid table or exterior point returns NaN and False.
    """
    z, inside = _estimate(table, point)
    if not inside:
        return C(D(wp.nan)), False
    s = table.mapping
    if _in_rectangle(s, z):
        result, ok = _newton(s, point, z)
        if ok:
            return result, True
    return rect_inverse(s, point)


class RectCauchy:
    """Prepare FP64 polygon-to-rectangle queries for a simple bounded polygon.

    Concave polygons are supported. Allocate once and call refresh after
    every change to the map. Pass data to rect_cauchy_inverse for estimates
    or rect_cauchy_refined for Newton convergence checks.

    Args:
        mapping: A RectMap or rectangle StripData from RectBatch.
        order: Number of Gauss-Jacobi nodes per half-edge. The workspace
            and per-point query cost scale linearly with order and vertex count.
        initialize: Build immediately and read back the device status. Set
            False before a device solve or when preparing for graph capture.
    """

    def __init__(self, mapping, order=12, *, initialize=True):
        s = mapping.data if isinstance(mapping, RectMap) else mapping
        if getattr(s, "_cls", None) is not StripData:
            raise TypeError("Expected a RectMap or rectangle StripData")
        if not s.rectangle:
            raise ValueError("RectCauchy requires a rectangle map")
        if s.w is None or s.w.ndim != 1 or s.w.size < 4:
            raise ValueError("Expected a polygon with at least four vertices")
        n = s.w.size
        if not 0 == s.indices[0] < s.indices[1] < s.indices[2] < s.indices[3] < n:
            raise ValueError("Expected four distinct rectangle corners in cyclic order starting at zero")
        order = operator.index(order)
        if order < 1 or 2 * n * order >= 2**31:
            raise ValueError("Expected a positive order with fewer than 2**31 total nodes")
        self.device = s.w.device
        if (
            any(a is None or a.device != self.device for a in (s.z, s.beta, s.rect_z, s.constant, s.periods, s.qdat))
            or any(a.shape != (n,) for a in (s.z, s.beta, s.rect_z))
            or s.constant.shape != (1,)
            or s.periods.shape != (1,)
            or s.qdat.ndim != 2
            or s.qdat.shape[0] == 0
            or s.qdat.shape[1] != 2 * (n + 1)
            or not 0 < s.tol < 1
        ):
            raise ValueError("Expected compatible rectangle parameters and quadrature data on one device")
        self.data = RectCauchyData()
        self.data.mapping = s
        self.data.z = wp.empty(2 * n * order, dtype=C, device=self.device)
        samples = _SAMPLES_PER_BLOCK if self.device.is_cuda else 1
        self._sample_blocks = (self.data.z.size + samples - 1) // samples
        self.data.w = wp.empty_like(self.data.z)
        self.data.weights = wp.empty_like(self.data.z)
        self.data.valid = wp.zeros(1, dtype=bool, device=self.device)
        self._exponents = wp.empty(n, dtype=D, device=self.device)
        self._rules = wp.empty((order, 2 * n), dtype=D, device=self.device)
        self._work = wp.empty((order, n), dtype=D, device=self.device)
        self._invalid = wp.empty(1, dtype=int, device=self.device)
        if initialize and not self.refresh().numpy()[0]:
            raise ValueError("Expected a solved bounded rectangle map with resolved boundary quadrature")

    def refresh(self):
        """Rebuild boundary data in place and return a one-element device validity flag.

        Capture these launches after a rectangle solve. Failed solves or
        invalid samples invalidate both query paths until a successful refresh.
        """
        s = self.data.mapping
        n = s.w.size
        self._invalid.zero_()
        wp.launch(_exponents_kernel, n, inputs=[s, self._exponents, self._invalid], device=self.device)
        wp.launch(
            _rules_kernel, n, inputs=[self._exponents, self._rules, self._work, self._invalid], device=self.device
        )
        wp.launch_tiled(
            _samples_kernel,
            dim=self._sample_blocks,
            inputs=[self.data, self._exponents, self._rules, self._invalid],
            block_dim=32,
            device=self.device,
        )
        wp.launch(_normalize_kernel, n, inputs=[self.data, self._invalid], device=self.device)
        wp.launch(_finish_kernel, 1, inputs=[self.data, self._invalid], device=self.device)
        return self.data.valid
