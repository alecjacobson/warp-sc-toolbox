"""Cooperative disk solves with linear workspace and no host convergence checks."""

import math
import warp as wp

from .canonical import DISK, MapData, _arc_midpoint, _edge_integral, dabsquad
from .core import C, D, PI, EPS, cis, div, mul, jacobi_column, turning_angle


@wp.struct
class DiskWork:
    """Own one map's mutable quadrature and side-length iteration buffers."""

    data: MapData
    off_diagonal: wp.array2d[D]
    gap: wp.array[D]
    ratio: wp.array[D]
    error: wp.array[D]
    iterations: wp.array[int]
    perimeter: wp.array[D]
    active: wp.array[int]


@wp.func
def _tile_initialize(work: DiskWork, lane: int):
    m = work.data
    n = m.w.shape[0]
    size = wp.block_dim()
    perimeter = D(0.0)
    exponent = D(0.0)
    invalid = int(0)
    if lane == 0:
        m.c[0] = C(D(wp.nan), D(wp.nan))
        work.error[0] = D(wp.inf)
        work.iterations[0] = 0
    for i in range(lane, n, size):
        length = wp.length(m.w[(i + 1) % n] - m.w[i])
        beta = turning_angle(m.w, i)
        m.beta[i] = beta
        work.gap[i] = length
        perimeter += length
        exponent += beta
        if not wp.isfinite(length) or length <= D(0.0) or not wp.isfinite(beta) or wp.abs(beta) >= D(1.0):
            invalid = 1
    bad = wp.tile_max(wp.tile(invalid))[0]
    winding = wp.tile_sum(wp.tile(exponent))[0]
    if bad != 0 or wp.abs(winding + D(2.0)) > D(1.0e-9):
        return False
    for i in range(lane, n + 1, size):
        jacobi_column(i, D(0.0), m.beta, D(0.0), m.q, work.off_diagonal)
    perimeter_sum = wp.tile_sum(wp.tile(perimeter))[0]
    if lane == 0:
        work.perimeter[0] = perimeter_sum
    return True


@wp.func
def _tile_place(work: DiskWork, lane: int):
    m = work.data
    n = m.w.shape[0]
    subtotal = D(0.0)
    for i in range(lane, n, wp.block_dim()):
        subtotal += work.gap[i]
    total = wp.tile_sum(wp.tile(subtotal))[0]
    # Warp's scan accepts 32-bit inputs. Accumulate the prefix in
    # double precision to keep small angular gaps distinguishable.
    smallest = D(1.0)
    if lane == 0:
        prefix = D(0.0)
        for i in range(n):
            gap = work.gap[(i + n - 1) % n] / total
            smallest = wp.min(smallest, gap)
            prefix += gap
            if i == n - 1:
                m.z[i] = C(D(1.0), D(0.0))
            else:
                m.z[i] = cis(D(2.0) * PI * prefix)
    min_gap = wp.tile_min(wp.tile(smallest))[0]
    return min_gap > D(8.0) * EPS


@wp.func
def _tile_update(work: DiskWork, lane: int, iteration: int):
    m = work.data
    n = m.w.shape[0]
    size = wp.block_dim()
    perimeter_sum = work.perimeter[0]
    # Compare normalized side lengths. A common scale is absorbed
    # into the complex multiplier once the ratios have converged.
    lengths = D(0.0)
    for i in range(lane, n, size):
        j = (i + 1) % n
        edge = work.ratio[i]
        lengths += edge
        work.ratio[i] = wp.length(m.w[j] - m.w[i]) / edge
    mapped = wp.tile_sum(wp.tile(lengths))[0]
    local_error = D(0.0)
    for i in range(lane, n, size):
        ratio = work.ratio[i] * mapped / perimeter_sum
        if not wp.isfinite(ratio) or ratio <= D(0.0):
            local_error = D(wp.inf)
        else:
            local_error = wp.max(local_error, wp.abs(ratio - D(1.0)))
            work.gap[i] = work.gap[i] * ratio
    error = wp.tile_max(wp.tile(local_error))[0]
    if lane == 0:
        work.error[0] = error
        work.iterations[0] = iteration + 1
    return error


@wp.func
def _tile_finalize(work: DiskWork, lane: int):
    m = work.data
    valid = int(0)
    if lane == 0:
        mid = _arc_midpoint(m.z[0], m.z[1])
        c = div(m.w[1] - m.w[0], _edge_integral(m, 0, 1, mid))
        if wp.isfinite(c) and wp.length_sq(c) > D(0.0):
            m.c[0] = c
            valid = 1
    return wp.tile_sum(wp.tile(valid))[0] == 1


@wp.func
def tile_solve_disk(work: DiskWork, lane: int, tol: D, maxiter: int):
    """Solve a bounded CCW disk problem using one tile. Return success to all lanes.

    Pass the last index from wp.tid() as lane. Every lane must participate.
    The last prevertex is 1. The two remaining disk automorphism parameters
    depend on the initial chord lengths. A failed solve invalidates data.c.
    """
    if not _tile_initialize(work, lane):
        return False
    m = work.data
    n = m.w.shape[0]
    for iteration in range(maxiter):
        if not _tile_place(work, lane):
            return False
        for i in range(lane, n, wp.block_dim()):
            j = (i + 1) % n
            mid = _arc_midpoint(m.z[i], m.z[j])
            edge = dabsquad(m, m.z[i], mid, i) + dabsquad(m, m.z[j], mid, j)
            work.ratio[i] = edge
        error = _tile_update(work, lane, iteration)
        if error <= tol:
            return _tile_finalize(work, lane)
        if not wp.isfinite(error):
            break
    return False


@wp.kernel(enable_backward=False)
def _solve_kernel(works: wp.array[DiskWork], tol: D, maxiter: int, status: wp.array[bool]):
    instance, lane = wp.tid()
    success = tile_solve_disk(works[instance], lane, tol, maxiter)
    if lane == 0:
        status[instance] = success


@wp.kernel(enable_backward=False)
def _start(works: wp.array[DiskWork], status: wp.array[bool]):
    instance, lane = wp.tid()
    work = works[instance]
    valid = _tile_initialize(work, lane)
    if valid:
        valid = _tile_place(work, lane)
    if lane == 0:
        status[instance] = False
        work.active[0] = int(valid)


@wp.func
def _node(m: MapData, i: int, j: int, mid: C, q: int):
    # With ordered prevertices, the nearest other prevertex is adjacent.
    # Subdivide crowded arcs using the same adaptive rule as the direct port.
    n = m.w.shape[0]
    other = (2 * i - j + n) % n
    a = m.z[i]
    near = wp.min(wp.length_sq(a - m.z[other]), wp.length_sq(a - m.z[j]))
    if D(4.0) * near < wp.length_sq(mid - a):
        if q == 0:
            return dabsquad(m, a, mid, i)
        return D(0.0)
    diff = div(mid, a)
    half = wp.atan2(diff[1], diff[0]) * D(0.5)
    offset = half * (D(1.0) + m.q[q, i])
    point = mul(a, cis(offset))
    # Evaluate the singular factor separately to avoid loss of precision.
    sinc = D(2.0) * wp.sin(D(0.5) * offset) / offset
    log_sum = D(0.0)
    for k in range(n):
        if k != i:
            log_sum += m.beta[k] * wp.log(wp.length_sq(point - m.z[k]))
    factor = wp.abs(half) * wp.pow(wp.abs(half) * sinc, m.beta[i])
    return factor * wp.exp(D(0.5) * log_sum) * m.q[q, i + n + 1]


@wp.kernel(enable_backward=False)
def _nodes(works: wp.array[DiskWork]):
    instance, q, i = wp.tid()
    work = works[instance]
    m = work.data
    if work.active[0] == 0 or i >= m.w.shape[0]:
        return
    j = (i + 1) % m.w.shape[0]
    mid = _arc_midpoint(m.z[i], m.z[j])
    work.off_diagonal[q, i] = _node(m, i, j, mid, q) + _node(m, j, i, mid, q)


@wp.kernel(enable_backward=False)
def _advance(works: wp.array[DiskWork], tol: D, iteration: int, status: wp.array[bool]):
    instance, lane = wp.tid()
    work = works[instance]
    if work.active[0] == 0:
        return
    for i in range(lane, work.gap.shape[0], wp.block_dim()):
        total = D(0.0)
        for q in range(work.data.q.shape[0]):
            total += work.off_diagonal[q, i]
        work.ratio[i] = total
    error = _tile_update(work, lane, iteration)
    keep_going = bool(False)
    if error <= tol:
        valid = _tile_finalize(work, lane)
        if lane == 0:
            status[instance] = valid
    elif wp.isfinite(error):
        keep_going = _tile_place(work, lane)
    if lane == 0:
        work.active[0] = int(keep_going)


class DiskBatch:
    """Allocate reusable disk parameter workspaces for a list of Warp vertex arrays.

    Each array must be a flat counterclockwise polygon without a duplicate
    closing vertex. Different instances can have different sizes. Keep the
    batch alive while kernels use its arrays of structs.
    """

    def __init__(self, vertices, order=10):
        if not vertices or order < 4:
            raise ValueError("Provide at least one polygon and a quadrature order >= 4")
        device = vertices[0].device
        self.device = device
        self._max_vertices = max(v.size for v in vertices)
        self._order = order
        self.maps = []
        self._storage = []
        for polygon in vertices:
            if polygon.dtype != C or polygon.ndim != 1:
                raise TypeError("Expected flat Warp vec2d arrays")
            n = polygon.size
            if n < 3 or polygon.device != device:
                raise ValueError("Each polygon needs at least three vertices on the same device")
            m = MapData()
            m.kind = DISK
            m.base = wp.empty(0, dtype=C, device=device)
            m.image = wp.empty(0, dtype=C, device=device)
            m.w = polygon
            m.z = wp.empty(n, dtype=C, device=device)
            m.beta = wp.empty(n, dtype=D, device=device)
            m.c = wp.empty(1, dtype=C, device=device)
            m.q = wp.empty((order, 2 * (n + 1)), dtype=D, device=device)
            m.tol = 10.0**-order
            w = DiskWork()
            w.data = m
            w.gap = wp.empty(n, dtype=D, device=device)
            w.ratio = wp.empty_like(w.gap)
            w.off_diagonal = wp.empty((order, n + 1), dtype=D, device=device)
            w.active = wp.empty(1, dtype=int, device=device)
            w.perimeter = wp.empty(1, dtype=D, device=device)
            w.error = wp.empty(1, dtype=D, device=device)
            w.iterations = wp.empty(1, dtype=int, device=device)
            self.maps.append(m)
            self._storage.append(w)
        self.work = wp.array(self._storage, dtype=DiskWork, device=device)
        self.status = wp.zeros(len(vertices), dtype=bool, device=device)

    def solve(self, tol=1.0e-8, maxiter=100, block_dim=128, *, distributed=False):
        """Launch a cooperative solve and return a device boolean array. Check it before querying."""
        if tol <= 0 or not math.isfinite(tol) or maxiter <= 0:
            raise ValueError("Require positive finite tolerance and iteration count")
        if block_dim not in (32, 64, 128, 256, 512):
            raise ValueError("Choose a power-of-two block dimension from 32 to 512")
        if distributed:
            # Graph-capturable schedule with device-side early exit. Reuse the
            # Jacobi temporary as quadrature-node storage between iterations.
            args = dict(dim=len(self.maps), block_dim=block_dim, device=self.device)
            wp.launch_tiled(_start, inputs=[self.work, self.status], **args)
            for iteration in range(maxiter):
                wp.launch(
                    _nodes,
                    dim=(len(self.maps), self._order, self._max_vertices),
                    inputs=[self.work],
                    device=self.device,
                )
                wp.launch_tiled(_advance, inputs=[self.work, tol, iteration, self.status], **args)
            return self.status
        wp.launch_tiled(
            _solve_kernel,
            dim=len(self.maps),
            inputs=[self.work, tol, maxiter, self.status],
            block_dim=block_dim,
            device=self.device,
        )
        return self.status
