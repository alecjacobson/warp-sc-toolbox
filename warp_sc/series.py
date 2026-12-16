"""Power series acceleration for inverse queries inside convex disk maps."""

import operator

import warp as wp

from .canonical import DISK, DiskMap, MapData, _nearest
from .core import EPS, C, D, div, mul, clog, cexp, turning_angle


@wp.struct
class DiskSeriesData:
    """Hold a snapshot of the normalized disk polynomial, independent of vertex count."""

    center: wp.array[C]
    constant: wp.array[C]
    coefficients: wp.array[C]
    valid: wp.array[bool]


@wp.kernel(enable_backward=False)
def _prepare(m: MapData, series: DiskSeriesData):
    series.valid[0] = False
    if not wp.isfinite(m.c[0]) or wp.length_sq(m.c[0]) == D(0):
        return
    # Convex CCW polygons have no right turns and total turning angle 2 pi.
    # Check the geometry as well as the exponents supplied by the caller.
    turn = D(0)
    exponent = D(0)
    n = m.w.shape[0]
    for i in range(n):
        if not wp.isfinite(m.w[i]) or m.w[i] == m.w[(i + 1) % n]:
            return
        if not wp.isfinite(m.z[i]) or wp.abs(wp.length_sq(m.z[i]) - D(1)) > D(32) * EPS:
            return
        angle = turning_angle(m.w, i)
        if not wp.isfinite(angle) or angle > D(0) or angle <= D(-1):
            return
        if not wp.isfinite(m.beta[i]) or m.beta[i] > D(0) or m.beta[i] <= D(-1):
            return
        turn += angle
        exponent += m.beta[i]
    slack = D(32) * EPS * D(n)
    if wp.abs(turn + D(2)) > slack or wp.abs(exponent + D(2)) > slack:
        return
    series.constant[0] = m.c[0]
    series.valid[0] = True


@wp.kernel(enable_backward=False)
def _center(m: MapData, series: DiskSeriesData):
    """Integrate toward zero using parallel sums of the log derivative."""
    _, lane = wp.tid()
    if not series.valid[0]:
        return
    n = m.w.shape[0]
    # Select the same endpoint as forward_map(m, 0). The radii can differ
    # by one ulp even for exact mathematical points on the unit circle.
    index = int(0)
    if lane == 0:
        index = _nearest(m.z, C())
    anchor = wp.tile_sum(wp.tile(index))[0]
    start = m.z[anchor]
    left = start
    s = int(anchor)
    integral = C()
    complete = bool(False)
    for panel in range(128):
        distance = D(wp.inf)
        for i in range(lane, n, wp.block_dim()):
            if i != s:
                distance = wp.min(distance, wp.length_sq(m.z[i] - left))
        nearest = wp.tile_min(wp.tile(distance))[0]
        fraction = wp.min(D(1), D(2) * wp.sqrt(nearest / wp.length_sq(left)))
        half = -left * (D(0.5) * fraction)
        col = wp.where(s < 0, n, s)
        factor = D(1)
        if s >= 0:
            factor = wp.pow(wp.length(half), m.beta[s])
        subtotal = C()
        for q in range(m.q.shape[0]):
            x = left + half * (D(1) + m.q[q, col])
            log_sum = C()
            for i in range(lane, n, wp.block_dim()):
                term = clog(-div(x - m.z[i], m.z[i]))
                if i == s:
                    term[0] = D(0)
                log_sum += m.beta[i] * term
            real = wp.tile_sum(wp.tile(log_sum[0]))[0]
            imag = wp.tile_sum(wp.tile(log_sum[1]))[0]
            subtotal += m.q[q, col + n + 1] * cexp(C(real, imag))
        integral += mul(half, subtotal) * factor
        if fraction >= D(1):
            complete = True
            break
        left += D(2) * half
        s = -1
    if lane == 0:
        center = m.w[anchor] + mul(m.c[0], integral)
        series.valid[0] = complete and wp.isfinite(center)
        series.center[0] = center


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
def _integrate_series(series: DiskSeriesData, moments: wp.array[C]):
    if not series.valid[0]:
        return
    # If f'/c = sum a_n z^n, then n*a_n = sum_{j=1}^n moments[j-1]*a_{n-j}.
    # Integrate term by term after completing the recurrence.
    a = series.coefficients
    a[0] = C(D(1), D(0))
    for n in range(1, a.shape[0]):
        total = C()
        for j in range(1, n + 1):
            total += mul(moments[j - 1], a[n - j])
        if not wp.isfinite(total):
            series.valid[0] = False
            return
        a[n] = total / D(n)
    for n in range(1, a.shape[0]):
        a[n] = a[n] / D(n + 1)


@wp.func
def series_inverse(series: DiskSeriesData, point: C, tol: D):
    """Invert a polygon point with a normalized forward residual tolerance.

    Return (preimage, True) if the polynomial residual plus the forward
    truncation bound is at most tol, in units of |f'(0)|. The bound applies
    in exact arithmetic for a solved map. It excludes floating-point
    roundoff, error in the original solve and quadrature error in f(0).
    It does not bound distance in the inverse domain.

    Invalid input, nonconvergence and insufficient polynomial degree return
    (NaN, False). Call inverse_map explicitly if such points need refinement.
    """
    nan = C(D(wp.nan), D(wp.nan))
    if not series.valid[0] or not wp.isfinite(point) or not wp.isfinite(tol) or tol <= D(0):
        return nan, False
    target = div(point - series.center[0], series.constant[0])
    if not wp.isfinite(target):
        return nan, False
    # Start with the linear inverse and keep all Newton iterates inside
    # the convergence disk. Evaluate the polynomial and slope together.
    z = target
    if wp.length_sq(z) > D(0.81):
        z = D(0.9) * wp.normalize(z)
    a = series.coefficients
    degree = a.shape[0]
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
                tail = wp.pow(radius, D(degree + 1)) / (D(1) - radius)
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
    return nan, False


class DiskSeries:
    """Precompute a disk polynomial for many interior inverse queries.

    Args:
        mapping: A DiskMap or disk MapData with a bounded convex CCW polygon.
        degree: Positive degree of the integrated polynomial. Increasing it
            extends the useful radius at a fixed tolerance.
        initialize: Build and validate immediately, reading a single device
            status flag. Set to False to allocate before a device-side solve.
            Call refresh after solving and whenever map parameters change.

    In a Warp kernel pass the data attribute to series_inverse.
    A refresh uses O(degree) storage, with one parallel reduction over the
    polygon per moment and a quadratic recurrence in the degree. Each Newton
    iteration costs O(degree) independently of the number of vertices.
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
        self.data.valid = wp.zeros(1, dtype=bool, device=device)
        self._moments = wp.empty(degree - 1, dtype=C, device=device)
        if initialize and not self.refresh().numpy()[0]:
            raise ValueError("DiskSeries requires a valid solved map of a bounded convex polygon")

    def refresh(self):
        """Rebuild in place and return a device flag indicating validity.

        Call after updating the original parameter arrays. The launches can
        be graph captured. An invalid solve or unsupported polygon disables
        all queries, including those using a previously valid series.
        """
        wp.launch(_prepare, 1, [self.mapping, self.data], device=self.device)
        wp.launch_tiled(_center, dim=1, inputs=[self.mapping, self.data], block_dim=128, device=self.device)
        if self._moments.size:
            wp.launch_tiled(
                _moments,
                dim=self._moments.size,
                inputs=[self.mapping, self.data, self._moments],
                block_dim=128,
                device=self.device,
            )
        wp.launch(_integrate_series, 1, [self.data, self._moments], device=self.device)
        return self.data.valid
