"""Single-precision cooperative disk solves for well-resolved polygons."""

import math
from enum import IntEnum

import warp as wp

from .batch import DiskBatch, DiskWork
from .core import C, D, jacobi_column

_EPS = wp.constant(1.1920928955078125e-7)
_PI = wp.constant(math.pi)
_FLOOR = wp.constant(64.0 * _EPS)
# Below sqrt(FLT_MIN) the squared norm loses relative precision, even for
# perfectly resolved coordinates and identical side-length ratios.
_MIN_EDGE = wp.constant(2.0**-63)


class DiskStatus32(IntEnum):
    """Explain the outcome of a native single-precision solve."""

    OK = 0
    TOLERANCE = 1
    INVALID_POLYGON = 2
    UNRESOLVED_EDGE = 3
    ANGLE_NOISE = 4
    UNRESOLVED_GAP = 5
    QUADRATURE = 6
    ITERATION_LIMIT = 7


@wp.struct
class DiskData32:
    """Store one FP32 disk solution. Only use it when the solve returned OK."""

    w: wp.array[wp.vec2f]
    z: wp.array[wp.vec2f]
    beta: wp.array[float]
    c: wp.array[wp.vec2f]


@wp.struct
class DiskWork32:
    """Store one polygon's solve buffers and diagnostics on the device."""

    data: DiskData32
    gap: wp.array[float]
    length: wp.array[float]
    error: wp.array[float]
    quadrature_error: wp.array[float]
    iterations: wp.array[int]
    angle_noise: wp.array[float]
    min_gap: wp.array[float]


@wp.func
def _cross(a: wp.vec2f, b: wp.vec2f):
    return a[0] * b[1] - a[1] * b[0]


@wp.func
def _initialize(work: DiskWork32, lane: int, tol: float):
    m = work.data
    n = m.w.shape[0]
    perimeter = wp.float32(0.0)
    winding = wp.float32(0.0)
    noise = wp.float32(0.0)
    status = int(DiskStatus32.OK)
    for i in range(lane, n, wp.block_dim()):
        previous = m.w[(i + n - 1) % n]
        vertex = m.w[i]
        following = m.w[(i + 1) % n]
        a = vertex - previous
        b = following - vertex
        incoming = wp.length(a)
        outgoing = wp.length(b)
        if not wp.isfinite(incoming) or not wp.isfinite(outgoing):
            status = wp.max(status, DiskStatus32.INVALID_POLYGON)
            continue
        # Perturb endpoints by one FP32 epsilon in norm. Dividing by
        # chord length estimates the resulting uncertainty in direction.
        left = _EPS * (wp.length(previous) + wp.length(vertex))
        right = _EPS * (wp.length(following) + wp.length(vertex))
        if incoming < _MIN_EDGE or outgoing < _MIN_EDGE or incoming <= 8.0 * left or outgoing <= 8.0 * right:
            status = wp.max(status, DiskStatus32.UNRESOLVED_EDGE)
            continue
        uncertainty = (left / incoming + right / outgoing) / _PI
        noise = wp.max(noise, uncertainty)
        beta = wp.atan2(_cross(b, a), wp.dot(a, b)) / _PI
        if uncertainty > tol or wp.min(wp.abs(beta), 1.0 - wp.abs(beta)) <= 4.0 * uncertainty:
            status = wp.max(status, DiskStatus32.ANGLE_NOISE)
        m.beta[i] = beta
        work.gap[i] = outgoing
        perimeter += outgoing
        winding += beta
    total = wp.tile_sum(wp.tile(perimeter))[0]
    turn = wp.tile_sum(wp.tile(winding))[0]
    worst = wp.tile_max(wp.tile(noise))[0]
    code = wp.tile_max(wp.tile(status))[0]
    if lane == 0:
        work.angle_noise[0] = worst
    if code == DiskStatus32.OK and (not wp.isfinite(total) or not wp.isfinite(turn) or wp.abs(turn + 2.0) > 1.0e-4):
        return DiskStatus32.INVALID_POLYGON, total
    return code, total


@wp.func
def _split(gap: float, scale: float):
    value = gap * scale
    high = wp.round(value)
    return wp.vec2f(high, value - high)


@wp.func
def _direction(prefix: wp.vec2f, total: wp.vec2f):
    # Subtract the nearest quarter turn while the coarse and fine parts
    # are still separate. This also keeps the trig arguments small.
    quarter = wp.round(4.0 * prefix[0] / total[0])
    residual = prefix - (0.25 * quarter) * total
    angle = (2.0 * _PI) * ((residual[0] + residual[1]) / (total[0] + total[1]))
    x = wp.cos(angle)
    y = wp.sin(angle)
    if quarter == 1.0:
        return wp.vec2f(-y, x)
    if quarter == 2.0:
        return wp.vec2f(-x, -y)
    if quarter == 3.0:
        return wp.vec2f(y, -x)
    return wp.vec2f(x, y)


@wp.func
def _place(work: DiskWork32, lane: int):
    # Each lane scans one contiguous segment. Start with the gap across
    # the seam so the final prevertex can be fixed at 1.
    n = work.gap.shape[0]
    chunk = (n - 1) // wp.block_dim() + 1
    first = lane * chunk
    last = wp.min(first + chunk, n)
    subtotal = wp.float32(0.0)
    least = float(wp.inf)
    for i in range(first, last):
        gap = work.gap[(i + n - 1) % n]
        subtotal += gap
        least = wp.min(least, gap)
    size = wp.tile_sum(wp.tile(subtotal))[0]
    if not wp.isfinite(size) or size <= 0.0:
        return False
    # Accumulating a tiny gap directly into an angle near 2*pi can lose
    # most of its significant bits. Scan the integral and fractional parts
    # separately in FP32. About 2^20 whole units fit in a complete turn.
    scale = 1048576.0 / size
    segment = wp.vec2f()
    for i in range(first, last):
        segment += _split(work.gap[(i + n - 1) % n], scale)
    high = wp.tile_scan_inclusive(wp.tile(segment[0]))
    low = wp.tile_scan_inclusive(wp.tile(segment[1]))
    total = wp.vec2f(high[wp.block_dim() - 1], low[wp.block_dim() - 1])
    previous = wp.max(0, lane - 1)
    base = wp.vec2f(high[previous], low[previous])
    if lane == 0:
        base = wp.vec2f()
    local = wp.vec2f()
    for i in range(first, last):
        local += _split(work.gap[(i + n - 1) % n], scale)
        if i == n - 1:
            work.data.z[i] = wp.vec2f(1.0, 0.0)
        else:
            work.data.z[i] = _direction(base + local, total)
    minimum = (2.0 * _PI) * (wp.tile_min(wp.tile(least))[0] / size)
    if lane == 0:
        work.min_gap[0] = minimum
    return wp.isfinite(minimum) and minimum > _FLOOR


# Positive nodes and weights for eight-point Gauss–Legendre on [-1, 1].
_NODES = wp.constant(wp.vec4f(0.1834346425, 0.5255324099, 0.7966664774, 0.9602898565))
_WEIGHTS = wp.constant(wp.vec4f(0.3626837834, 0.3137066459, 0.2223810345, 0.1012285363))


@wp.func
def _width(a: wp.vec2f, b: wp.vec2f):
    angle = wp.atan2(_cross(a, b - a), wp.dot(a, b))
    return wp.where(angle < 0.0, angle + 2.0 * _PI, angle)


@wp.func(inline=False)
def _half_arc(m: DiskData32, i: int, arc: float, panels: int):
    # A signed offset s = arc * t^p converts |s|^beta ds to
    # p * |arc|^(1+beta) * t dt. This removes the endpoint singularity
    # analytically, even when s is too small to displace the prevertex.
    beta = m.beta[i]
    power = 2.0 / (1.0 + beta)
    a = m.z[i]
    tangent = wp.vec2f(-a[1], a[0])
    integral = wp.float32(0.0)
    for q in range(8 * panels):
        node = _NODES[q % 4]
        t = (float(q // 8) + 0.5 * (1.0 + wp.where(q % 8 < 4, node, -node))) / float(panels)
        offset = arc * wp.pow(t, power)
        sine = wp.sin(0.5 * offset)
        delta = (-2.0 * sine * sine) * a + wp.sin(offset) * tangent
        log_sum = wp.float32(0.0)
        if wp.abs(offset) > 1.0e-4:
            log_sum = beta * wp.log(2.0 * sine / offset)
        for k in range(m.z.shape[0]):
            if k != i:
                distance2 = wp.length_sq((a - m.z[k]) + delta)
                log_sum += (0.5 * m.beta[k]) * wp.log(distance2)
        integral += _WEIGHTS[q % 4] * t * wp.exp(log_sum)
    return (0.5 * power / float(panels)) * wp.pow(wp.abs(arc), 1.0 + beta) * integral


@wp.func
def _lengths(work: DiskWork32, lane: int, panels: int):
    m = work.data
    n = m.z.shape[0]
    total = wp.float32(0.0)
    discrepancy = wp.float32(0.0)
    for i in range(lane, n, wp.block_dim()):
        j = (i + 1) % n
        half = 0.5 * _width(m.z[i], m.z[j])
        value = _half_arc(m, i, half, panels) + _half_arc(m, j, -half, panels)
        if not wp.isfinite(value) or value <= 0.0:
            discrepancy = wp.inf
        elif panels > 1:
            discrepancy = wp.max(discrepancy, wp.abs(value / work.length[i] - 1.0))
        work.length[i] = value
        total += value
    return wp.tile_sum(wp.tile(total))[0], wp.tile_max(wp.tile(discrepancy))[0]


@wp.func
def _multiplier(m: DiskData32, lane: int, scale: float):
    # The derivative along an open side has constant argument. Match
    # the tangent at the first arc midpoint and use the perimeter ratio
    # for magnitude. This avoids integration along a second complex path.
    a = m.z[0]
    half = 0.5 * _width(a, m.z[1])
    mid = wp.cos(half) * a + wp.sin(half) * wp.vec2f(-a[1], a[0])
    phase = wp.float32(0.0)
    for k in range(lane, m.z.shape[0], wp.block_dim()):
        diff = mid - m.z[k]
        phase += m.beta[k] * wp.atan2(_cross(diff, m.z[k]), 0.5 * wp.length_sq(diff))
    phase_sum = wp.tile_sum(wp.tile(phase))[0]
    edge = m.w[1] - m.w[0]
    rotation = wp.atan2(edge[1], edge[0]) - wp.atan2(mid[1], mid[0]) - 0.5 * _PI - phase_sum
    multiplier = scale * wp.vec2f(wp.cos(rotation), wp.sin(rotation))
    valid = wp.int32(0)
    if lane == 0 and wp.isfinite(multiplier) and wp.length(multiplier) > 0.0:
        m.c[0] = multiplier
        valid = 1
    # Synchronize before callers use the multiplier from another lane.
    if wp.tile_sum(wp.tile(valid))[0] == 0:
        return DiskStatus32.QUADRATURE
    return DiskStatus32.OK


@wp.func
def tile_solve_disk32(work: DiskWork32, lane: int, tol: float, maxiter: int):
    """Solve one CCW polygon using every lane in a block and return a DiskStatus32 code.

    Pass the final tiled index as lane. The tolerance is the largest
    relative mismatch of normalized side lengths. Use at least 64 FP32
    epsilons. A failed solve leaves a NaN multiplier. No Tape support.
    """
    m = work.data
    n = m.w.shape[0]
    if lane == 0:
        m.c[0] = wp.vec2f(wp.nan, wp.nan)
        work.iterations[0] = 0
        work.error[0] = wp.inf
        work.quadrature_error[0] = wp.inf
        work.min_gap[0] = wp.nan
        work.angle_noise[0] = wp.nan
    if not wp.isfinite(tol) or tol < _FLOOR:
        return DiskStatus32.TOLERANCE
    code, perimeter = _initialize(work, lane, tol)
    if code != DiskStatus32.OK:
        return code
    panels = wp.int32(1)
    for iteration in range(maxiter + 1):
        if panels == 1:
            if iteration == maxiter:
                return DiskStatus32.ITERATION_LIMIT
            if not _place(work, lane):
                return DiskStatus32.UNRESOLVED_GAP
            if lane == 0:
                work.iterations[0] = iteration + 1
        mapped, discrepancy = _lengths(work, lane, panels)
        if not wp.isfinite(mapped) or mapped <= 0.0 or not wp.isfinite(discrepancy):
            return DiskStatus32.QUADRATURE
        scale = perimeter / mapped
        local_error = wp.float32(0.0)
        for i in range(lane, n, wp.block_dim()):
            target = wp.length(m.w[(i + 1) % n] - m.w[i])
            ratio = target / (work.length[i] * scale)
            if not wp.isfinite(ratio) or ratio <= 0.0:
                local_error = wp.inf
            else:
                local_error = wp.max(local_error, wp.abs(ratio - 1.0))
                if panels == 1:
                    work.gap[i] = work.gap[i] * ratio
        error = wp.tile_max(wp.tile(local_error))[0]
        if lane == 0:
            work.error[0] = error
        if not wp.isfinite(error):
            return DiskStatus32.QUADRATURE
        if panels == 2:
            if lane == 0:
                work.quadrature_error[0] = discrepancy
            if discrepancy > tol or error > tol:
                return DiskStatus32.QUADRATURE
            return _multiplier(m, lane, scale)
        if error <= tol:
            # Re-evaluate at the same stored, rounded prevertices using
            # double the panel count. Do not iterate on the finer rule.
            panels = 2
    return DiskStatus32.ITERATION_LIMIT


@wp.kernel(enable_backward=False)
def _solve_kernel(works: wp.array[DiskWork32], tol: float, maxiter: int, status: wp.array[int]):
    instance, lane = wp.tid()
    result = tile_solve_disk32(works[instance], lane, tol, maxiter)
    if lane == 0:
        status[instance] = result


@wp.kernel(enable_backward=False)
def _promote_kernel(
    sources: wp.array[DiskWork32], codes: wp.array[int], targets: wp.array[DiskWork], success: wp.array[bool]
):
    instance, lane = wp.tid()
    source = sources[instance].data
    target = targets[instance]
    m = target.data
    if lane == 0:
        success[instance] = False
        m.c[0] = C(D(wp.nan), D(wp.nan))
    if codes[instance] != DiskStatus32.OK:
        return
    n = m.z.shape[0]
    invalid = wp.int32(0)
    for i in range(lane, n + 1, wp.block_dim()):
        if i < n:
            m.w[i] = C(source.w[i])
            m.z[i] = wp.normalize(C(source.z[i]))
            m.beta[i] = D(source.beta[i])
        jacobi_column(i, D(0), m.beta, D(0), m.q, target.off_diagonal)
        for j in range(m.q.shape[0]):
            if not wp.isfinite(m.q[j, i]) or not wp.isfinite(m.q[j, i + n + 1]):
                invalid = 1
    valid = wp.tile_max(wp.tile(invalid))[0] == 0
    if lane == 0 and valid:
        m.c[0] = C(source.c[0])
        success[instance] = True


class DiskBatch32:
    """Allocate reusable FP32 storage for one or more bounded, simple CCW polygons.

    Supply flat Warp vec2f arrays on one device without a repeated closing
    vertex. Keep this object alive for every launch that uses its workspaces.
    Center the polygon before rounding coordinates to FP32 where possible.
    """

    def __init__(self, vertices):
        if not vertices:
            raise ValueError("Provide at least one polygon")
        if any(not isinstance(v, wp.array) or v.dtype != wp.vec2f or v.ndim != 1 for v in vertices):
            raise TypeError("Expected flat Warp vec2f arrays")
        self.device = vertices[0].device
        self.maps = []
        self.diagnostics = []
        for polygon in vertices:
            n = polygon.size
            if n < 3 or polygon.device != self.device:
                raise ValueError("Each polygon needs at least three vertices on the same device")
            m = DiskData32()
            m.w = polygon
            m.z = wp.empty_like(polygon)
            m.c = wp.empty(1, dtype=wp.vec2f, device=self.device)
            m.beta = wp.empty(n, dtype=float, device=self.device)
            work = DiskWork32()
            work.data = m
            work.gap = wp.empty_like(m.beta)
            work.length = wp.empty_like(m.beta)
            work.error = wp.empty(1, dtype=float, device=self.device)
            work.quadrature_error = wp.empty_like(work.error)
            work.angle_noise = wp.empty_like(work.error)
            work.min_gap = wp.empty_like(work.error)
            work.iterations = wp.empty(1, dtype=int, device=self.device)
            self.maps.append(m)
            self.diagnostics.append(work)
        self.work = wp.array(self.diagnostics, dtype=DiskWork32, device=self.device)
        self.status = wp.full(len(vertices), int(DiskStatus32.ITERATION_LIMIT), dtype=int, device=self.device)

    def solve(self, tol=5.0e-5, maxiter=100, block_dim=128):
        """Launch the native FP32 solve and return device integer codes. Check for DiskStatus32.OK."""
        if tol <= 0 or not math.isfinite(tol) or maxiter <= 0:
            raise ValueError("Require positive finite tolerance and iteration count")
        if block_dim not in (32, 64, 128, 256, 512):
            raise ValueError("Choose a power-of-two block dimension from 32 to 512")
        wp.launch_tiled(
            _solve_kernel,
            dim=len(self.maps),
            inputs=[self.work, tol, maxiter, self.status],
            block_dim=block_dim,
            device=self.device,
        )
        return self.status

    def promote(self, target: DiskBatch):
        """Overwrite a matching FP64 batch with the parameters and fresh query quadrature.

        Give each polygon a writable destination span disjoint from all other
        outputs and FP32 vertex arrays. The target vertices are overwritten. Return target.status
        as device booleans. Use only successful maps. This conversion preserves
        the accuracy limits of the FP32 solve.
        """
        if not isinstance(target, DiskBatch):
            raise TypeError("Expected a DiskBatch destination")
        if target.device != self.device or [m.w.size for m in target.maps] != [m.w.size for m in self.maps]:
            raise ValueError("Destination must match device, polygon count and vertex counts")
        # Read-only sources may overlap each other. Sweep spans by start
        # address to catch every overlap involving a write in O(B log B).
        spans = []
        for batch, writable, dtype in ((self, False, wp.vec2f), (target, True, C)):
            width = wp.types.type_size_in_bytes(dtype)
            for m in batch.maps:
                stride = m.w.strides[0]
                if writable and abs(stride) < width:
                    raise ValueError("Destination vertex stride must fit one vec2d without overlap")
                end = m.w.ptr + (m.w.size - 1) * stride
                spans.append((min(m.w.ptr, end), max(m.w.ptr, end) + width, writable))
        spans.sort()
        write_end = 0
        any_end = 0
        for start, end, writable in spans:
            if start < write_end or (writable and start < any_end):
                raise ValueError("Each target polygon needs separate writable vertices disjoint from all sources")
            if writable:
                write_end = end
            any_end = max(any_end, end)
        wp.launch_tiled(
            _promote_kernel,
            dim=len(self.maps),
            inputs=[self.work, self.status, target.work, target.status],
            block_dim=128,
            device=self.device,
        )
        return target.status
