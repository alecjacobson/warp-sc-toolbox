"""Power series acceleration for inverse queries inside convex disk maps."""

import operator

import warp as wp

from .batch_finalize import tile_disk_quadrature_rows
from .canonical import DISK, DiskMap, MapData
from .core import EPS, C, D, div, mul, turning_angle

# Bound the sum of all discarded coefficient magnitudes on the unit disk.
_PREFIX_BUDGET = wp.constant(D(1.0e-14))


@wp.struct
class DiskSeriesData:
    """Hold a read-only snapshot of the normalized disk polynomial.

    Use DiskSeries.refresh to update the coefficients and their truncation
    metadata together. Hand-built snapshots without metadata use all terms.
    """

    center: wp.array[C]
    constant: wp.array[C]
    coefficients: wp.array[C]
    valid: wp.array[bool]
    # Optional, nondifferentiable metadata. Keep private so Tape skips
    # the absent array in manually constructed snapshots.
    _prefix: wp.array[int]


@wp.kernel(enable_backward=False)
def _prepare(m: MapData, series: DiskSeriesData, anchor: wp.array[int]):
    """Check convexity and select the same integration anchor as forward_map(m, 0)."""
    _, lane = wp.tid()
    if lane == 0:
        series.valid[0] = False
    if not wp.isfinite(m.c[0]) or wp.length_sq(m.c[0]) == D(0):
        return
    n = m.w.shape[0]
    turn = D(0)
    exponent = D(0)
    bad = wp.int32(0)
    distance = D(wp.inf)
    index = int(n)
    for i in range(lane, n, wp.block_dim()):
        # A mathematically unit prevertex can differ by an ulp in radius.
        # Use the exact squared-distance comparison from canonical._nearest.
        radius = wp.length_sq(C() - m.z[i])
        if radius < distance:
            distance = radius
            index = i
        if not wp.isfinite(m.w[i]) or m.w[i] == m.w[(i + 1) % n]:
            bad = 1
        if not wp.isfinite(radius) or wp.abs(radius - D(1)) > D(32) * EPS:
            bad = 1
        angle = turning_angle(m.w, i)
        if not wp.isfinite(angle) or angle > D(0) or angle <= D(-1):
            bad = 1
        if not wp.isfinite(m.beta[i]) or m.beta[i] > D(0) or m.beta[i] <= D(-1):
            bad = 1
        turn += angle
        exponent += m.beta[i]
    invalid = wp.tile_max(wp.tile(bad))[0]
    winding = wp.tile_sum(wp.tile(turn))[0]
    weight = wp.tile_sum(wp.tile(exponent))[0]
    slack = D(32) * EPS * D(n)
    if invalid != 0 or wp.abs(winding + D(2)) > slack or wp.abs(weight + D(2)) > slack:
        return
    closest = wp.tile_min(wp.tile(distance))[0]
    # Choose the smallest original index on ties, regardless of lane order.
    first = wp.tile_min(wp.tile(wp.where(distance == closest, index, n)))[0]
    if lane == 0:
        anchor[0] = first
        series.constant[0] = m.c[0]
        series.valid[0] = True


@wp.kernel(enable_backward=False)
def _center(m: MapData, series: DiskSeriesData, anchor: wp.array[int], rows: wp.array[C]):
    """Integrate toward zero with a CUDA block per quadrature row."""
    q, lane = wp.tid()
    if not series.valid[0]:
        return
    # On CPU a single block integrates all rows in one adaptive pass.
    span = (m.q.shape[0] - 1) // rows.shape[0] + 1
    start = q * span
    stop = wp.min(start + span, m.q.shape[0])
    integral = tile_disk_quadrature_rows(m, anchor[0], C(), lane, start, stop)
    if lane == 0:
        rows[q] = integral


@wp.kernel(enable_backward=False)
def _moments(m: MapData, series: DiskSeriesData, moments: wp.array[C]):
    j, lane = wp.tid()
    if not series.valid[0]:
        return
    # Compute the coefficients of the logarithmic derivative f''/f'.
    # Use integer powers to avoid a trigonometric round trip.
    value = C()
    for i in range(lane, m.z.shape[0], wp.block_dim()):
        base = div(C(D(1), D(0)), m.z[i])
        term = C(-m.beta[i], D(0))
        power = j + 1
        while power > 0:
            if power % 2 == 1:
                term = mul(term, base)
            base = mul(base, base)
            power = power // 2
        value += term
    real = wp.tile_sum(wp.tile(value[0]))[0]
    imag = wp.tile_sum(wp.tile(value[1]))[0]
    if lane == 0:
        moments[j] = C(real, imag)


@wp.kernel(enable_backward=False)
def _integrate_series(
    m: MapData, series: DiskSeriesData, moments: wp.array[C], anchor: wp.array[int], rows: wp.array[C]
):
    _, lane = wp.tid()
    if not series.valid[0]:
        return
    integral = C()
    for q in range(lane, rows.shape[0], wp.block_dim()):
        integral += rows[q]
    summed = C(wp.tile_sum(wp.tile(integral[0]))[0], wp.tile_sum(wp.tile(integral[1]))[0])
    center = m.w[anchor[0]] + mul(series.constant[0], summed)
    if not wp.isfinite(center):
        if lane == 0:
            series.valid[0] = False
        return
    # If f'/c = sum a_n z^n, then n*a_n = sum_{i=0}^{n-1} moments[n-i-1]*a_i.
    # The same lane always writes and reads a_i. Only sums cross lanes.
    a = series.coefficients
    if lane == 0:
        series.center[0] = center
        a[0] = C(D(1), D(0))
    for n in range(1, a.shape[0]):
        partial = C()
        for i in range(lane, n, wp.block_dim()):
            partial += mul(moments[n - i - 1], a[i])
        total = C(wp.tile_sum(wp.tile(partial[0]))[0], wp.tile_sum(wp.tile(partial[1]))[0])
        if not wp.isfinite(total):
            if lane == 0:
                series.valid[0] = False
            return
        if lane == n % wp.block_dim():
            a[n] = total / D(n)
    # Integrate term by term after completing the recurrence.
    # At most degree terms can be omitted. The triangle inequality then
    # bounds the omitted polynomial on the entire closed unit disk.
    limit = _PREFIX_BUDGET / D(a.shape[0])
    last = wp.int32(0)
    for n in range(lane, a.shape[0], wp.block_dim()):
        a[n] = a[n] / D(n + 1)
        if wp.length(a[n]) > limit:
            last = n
    prefix = wp.tile_max(wp.tile(last))[0] + 1
    if lane == 0:
        series._prefix[0] = prefix


@wp.func
def _power(radius: D, exponent: int):
    """Raise a disk radius to a positive integer power by repeated squaring."""
    product = D(1)
    factor = radius
    power = exponent
    while power > 0:
        if power % 2 == 1:
            product *= factor
        power = power // 2
        factor *= factor
    return product


@wp.func
def _series_newton(a: wp.array[C], target: C, degree: int, omitted: D, tol: D):
    # Start with the linear inverse and keep all Newton iterates inside
    # the convergence disk. Evaluate the polynomial and slope together.
    z = target
    if wp.length_sq(z) > D(0.81):
        z = D(0.9) * wp.normalize(z)
    for iteration in range(24):
        value = a[degree - 1]
        slope = C()
        for j in range(degree - 2, -1, -1):
            slope = mul(slope, z) + value
            value = mul(value, z) + a[j]
        slope = mul(slope, z) + value
        residual = mul(value, z) - target
        error = wp.length(residual)
        if error <= tol:
            # |z_k|=1, beta_k<=0 and sum(-beta_k)=2 imply |moments[j]|<=2.
            # The recurrence gives |a_n|<=n+1 by induction. Hence the
            # integrated polynomial's coefficients have magnitude <=1.
            radius = wp.length(z)
            if radius < D(1):
                tail = _power(radius, a.shape[0] + 1) / (D(1) - radius)
                if omitted > D(0):
                    tail += omitted * _power(radius, degree + 1)
                if error + tail <= tol:
                    return z, True
        if not wp.isfinite(slope) or wp.length_sq(slope) == D(0):
            break
        step = div(residual, slope)
        candidate = z - step
        for _ in range(12):
            if wp.length_sq(candidate) < D(1):
                break
            step *= D(0.5)
            candidate = z - step
        if not wp.isfinite(candidate) or wp.length_sq(candidate) >= D(1) or candidate == z:
            break
        z = candidate
    return C(D(wp.nan), D(wp.nan)), False


@wp.func
def _series_root(series: DiskSeriesData, point: C, tol: D):
    """Return the root, success flag and polynomial degree used by the point adjoint."""
    nan = C(D(wp.nan), D(wp.nan))
    if not series.valid[0] or not wp.isfinite(point) or not wp.isfinite(tol) or tol <= D(0):
        return nan, False, 0
    target = div(point - series.center[0], series.constant[0])
    if not wp.isfinite(target):
        return nan, False, 0
    a = series.coefficients
    degree = a.shape[0]
    # Reserve at most 1% of tolerance for omitted terms. Only shorten
    # when doing so saves at least half the polynomial work on success.
    if series._prefix.shape[0] > 0 and tol >= D(100) * _PREFIX_BUDGET:
        shortened = series._prefix[0]
        if shortened > 0 and shortened <= degree // 2:
            value, accepted = _series_newton(a, target, shortened, _PREFIX_BUDGET, tol)
            if accepted:
                return value, True, shortened
    z, ok = _series_newton(a, target, degree, D(0), tol)
    return z, ok, degree


@wp.func
def series_inverse(series: DiskSeriesData, point: C, tol: D):
    """Invert a point in a bounded convex polygon using a prepared disk series.

    Return (preimage, True) if the polynomial residual plus the forward
    truncation bound is at most tol, in units of |f'(0)|. The bound applies
    in exact arithmetic for a solved map. It excludes floating-point
    roundoff, error in the original solve and quadrature error in f(0).
    It does not bound distance in the inverse domain.

    Smooth maps may use a shorter polynomial. The acceptance test
    includes the sum bound for its omitted coefficients. If that test
    fails, retry with all terms. The point adjoint uses the slope of
    the polynomial that passed.

    Invalid input, nonconvergence and insufficient polynomial degree return
    (NaN, False). Even an interior point can fail near the boundary. To
    retry, call inverse_map explicitly on the same successfully solved map.
    """
    z, ok, _degree = _series_root(series, point, tol)
    return z, ok


class DiskSeries:
    """Precompute a forward polynomial for inverse queries in a bounded convex polygon.

    The truncation bound uses convexity. For a nonconvex target use
    inverse_map directly.

    Args:
        mapping: A DiskMap or disk MapData with a bounded convex CCW polygon.
        degree: Positive degree of the integrated polynomial. Increasing it
            extends the useful radius at a fixed tolerance.
        initialize: Build and validate immediately, reading a single device
            status flag. Set to False to allocate before a device-side solve.
            Call refresh after solving and whenever map parameters change.

    In a Warp kernel pass the data attribute to series_inverse.
    A refresh uses O(degree + quadrature order) storage, with a parallel
    reduction over the polygon per moment and a quadratic recurrence in
    the degree. Each Newton iteration costs O(degree) independently of the
    number of vertices.
    """

    def __init__(self, mapping, degree=96, *, initialize=True):
        m = mapping.data if isinstance(mapping, DiskMap) else mapping
        if getattr(m, "_cls", None) is not MapData:
            raise TypeError("Expected a DiskMap or disk MapData")
        if m.kind != DISK:
            raise ValueError("DiskSeries requires a disk map")
        degree = operator.index(degree)
        if degree < 1 or degree >= 2**31 - 1:
            raise ValueError("Expected a positive polynomial degree that fits a Warp array")
        if m.w is None or m.w.ndim != 1 or m.w.size < 3:
            raise ValueError("Expected a polygon with at least three vertices")
        device = m.w.device
        if (
            any(arr is None or arr.device != device for arr in (m.z, m.beta, m.c, m.q))
            or m.z.shape != m.w.shape
            or m.beta.shape != m.w.shape
            or m.c.shape != (1,)
            or m.q.ndim != 2
            or m.q.shape[0] == 0
            or m.q.shape[1] != 2 * (m.w.size + 1)
            or not 0 < m.tol < 1
        ):
            raise ValueError("Expected compatible disk parameters and quadrature data on one device")
        self.mapping = m
        self.device = device
        self.data = DiskSeriesData()
        self.data.center = wp.empty(1, dtype=C, device=device)
        self.data.constant = wp.empty(1, dtype=C, device=device)
        self.data.coefficients = wp.empty(degree, dtype=C, device=device)
        self.data._prefix = wp.empty(1, dtype=int, device=device)
        self.data.valid = wp.zeros(1, dtype=bool, device=device)
        self._moments = wp.empty(degree - 1, dtype=C, device=device)
        self._anchor = wp.empty(1, dtype=int, device=device)
        self._rows = wp.empty(m.q.shape[0] if device.is_cuda else 1, dtype=C, device=device)
        if initialize and not self.refresh().numpy()[0]:
            raise ValueError("DiskSeries requires a valid solved map of a bounded convex polygon")

    def refresh(self):
        """Rebuild in place and return a device flag indicating validity.

        Call after updating the original parameter arrays. The launches can
        be graph captured. An invalid solve or unsupported polygon disables
        all queries, including those using a previously valid series.
        The center uses the same nearest vertex as forward_map at zero,
        including ties. Parallel summation can change the last few bits.
        """
        args = [self.mapping, self.data, self._anchor]
        wp.launch_tiled(_prepare, dim=1, inputs=args, block_dim=128, device=self.device)
        wp.launch_tiled(_center, dim=self._rows.size, inputs=[*args, self._rows], block_dim=128, device=self.device)
        if self._moments.size:
            wp.launch_tiled(
                _moments,
                dim=self._moments.size,
                inputs=[self.mapping, self.data, self._moments],
                block_dim=128,
                device=self.device,
            )
        wp.launch_tiled(
            _integrate_series,
            dim=1,
            inputs=[self.mapping, self.data, self._moments, self._anchor, self._rows],
            block_dim=32,
            device=self.device,
        )
        return self.data.valid
