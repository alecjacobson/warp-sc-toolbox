"""Cooperative upper half-plane and exterior solves for bounded polygons."""

import math

import warp as wp

from .batch import DiskBatch, DiskWork, _tile_initialize, tile_solve_disk
from .batch_node import tile_node
from .batch_place import tile_place_disk
from .canonical import EXTERIOR, HALF_PLANE, MapData, _arc_midpoint, _product, dabsquad
from .core import EPS, PI, C, D, cexp, clog, conj, div, jacobi_column, mul, turning_angle

_PENDING = wp.constant(-1)
_SOLVED = wp.constant(0)
_INVALID = wp.constant(1)
_NOT_CONVERGED = wp.constant(2)
_CROWDED = wp.constant(3)
_NUMERICAL = wp.constant(4)


@wp.struct
class CanonicalDiagnostics:
    """Report termination, convergence, prevertex spacing and exterior closure."""

    code: int
    iterations: int
    error: D
    min_gap: D
    closure: D


@wp.struct
class CanonicalWork:
    """Bind a solved canonical map and mutable scratch space to one input polygon."""

    data: MapData
    disk: DiskWork
    diagnostics: wp.array[CanonicalDiagnostics]
    index: int


@wp.func
def _cayley(z: C):
    # i(1+z)/(1-z) on the unit circle. Avoid cancellation near z=1.
    if z[0] > D(0):
        return -(D(1) + z[0]) / z[1]
    return -z[1] / (D(1) - z[0])


@wp.func
def _normalize_hpl(work: CanonicalWork, lane: int):
    disk = work.disk.data
    m = work.data
    n = m.z.shape[0]
    # Follow HplMap's -1, +1, infinity normalization even though the
    # intermediate disk map only fixed its final prevertex.
    left = _cayley(disk.z[0])
    right = _cayley(disk.z[n - 2])
    scale = D(2) / (right - left)
    center = C(D(-1) - scale * left, scale)
    if not wp.isfinite(center) or scale <= D(0):
        return _CROWDED, D(0)
    for i in range(lane, n, wp.block_dim()):
        x = D(wp.inf)
        if i == 0:
            x = D(-1)
        elif i == n - 2:
            x = D(1)
        elif i < n - 1:
            x = D(-1) + scale * (_cayley(disk.z[i]) - left)
        m.z[i] = C(x, D(0))

    # Transfer all finite singular rules and the regular rule. Infinity
    # has no column in the half-plane integral.
    for k in range(lane, n * m.q.shape[0], wp.block_dim()):
        row = k // n
        j = k % n
        src = wp.where(j == n - 1, n, j)
        m.q[row, j] = disk.q[row, src]
        m.q[row, j + n] = disk.q[row, src + n + 1]

    # The derivative at disk zero fixes the multiplier without another
    # singular quadrature. The normalized Cayley derivative is 2i*scale.
    log_sum = C()
    for i in range(lane, n - 1, wp.block_dim()):
        log_sum += m.beta[i] * clog(center - m.z[i])
    real = wp.tile_sum(wp.tile(log_sum[0]))[0]
    imag = wp.tile_sum(wp.tile(log_sum[1]))[0]
    c = div(disk.c[0], mul(C(D(0), D(2) * scale), cexp(C(real, imag))))
    smallest = D(wp.inf)
    for i in range(lane, n - 2, wp.block_dim()):
        gap = m.z[i + 1][0] - m.z[i][0]
        if not wp.isfinite(gap):
            gap = D(0)
        smallest = wp.min(smallest, gap)
    spacing = wp.tile_min(wp.tile(smallest))[0]
    if spacing <= wp.max(D(16) * EPS, D(2) * m.tol):
        return _CROWDED, spacing
    if not wp.isfinite(c) or wp.length_sq(c) == D(0):
        return _NUMERICAL, spacing
    if lane == 0:
        m.c[0] = c
    return _SOLVED, spacing


@wp.func
def _begin_exterior(work: CanonicalWork, lane: int):
    disk = work.disk
    m = work.data
    n = m.w.shape[0]
    if not _tile_initialize(disk, lane):
        return _INVALID
    # Reverse orientation so that the unbounded domain lies on the left.
    # Recompute angles from the input instead of reversing the shared
    # exponent array in place. The disk grid kernels read these same arrays.
    smallest = D(wp.inf)
    for i in range(lane, n, wp.block_dim()):
        j = n - 1 - i
        m.w[i] = disk.data.w[j]
        m.beta[i] = -turning_angle(disk.data.w, j)
        disk.gap[i] = wp.length(disk.data.w[j] - disk.data.w[(j + n - 1) % n])
        smallest = wp.min(smallest, disk.gap[i])
    # Synchronize the reversed gaps before other lanes read them.
    if wp.tile_min(wp.tile(smallest))[0] <= D(0):
        return _INVALID
    if not tile_place_disk(m.z, disk.gap, lane):
        return _CROWDED
    failed = wp.int32(0)
    for i in range(lane, n + 1, wp.block_dim()):
        jacobi_column(i, D(0), m.beta, D(0), m.q, disk.off_diagonal)
        for row in range(m.q.shape[0]):
            if not wp.isfinite(m.q[row, i]) or not wp.isfinite(m.q[row, i + n + 1]):
                failed = 1
    if wp.tile_max(wp.tile(failed))[0] != 0:
        return _NUMERICAL

    return _PENDING


@wp.func
def _advance_exterior(work: CanonicalWork, lane: int, tol: D, iteration: int, maxiter: int):
    disk = work.disk
    m = work.data
    n = m.z.shape[0]
    residue = C()
    smallest = D(wp.inf)
    for i in range(lane, n, wp.block_dim()):
        j = (i + 1) % n
        residue += m.beta[i] * conj(m.z[i])
        smallest = wp.min(smallest, wp.length(m.z[i] - m.z[j]))
    spacing = wp.tile_min(wp.tile(smallest))[0]
    if spacing <= wp.max(D(16) * EPS, D(2) * m.tol):
        return _CROWDED, spacing, D(wp.inf)
    real = wp.tile_sum(wp.tile(residue[0]))[0]
    imag = wp.tile_sum(wp.tile(residue[1]))[0]
    subtotal = D(0)
    for i in range(lane, n, wp.block_dim()):
        subtotal += disk.ratio[i]
    perimeter = wp.tile_sum(wp.tile(subtotal))[0]
    if not wp.isfinite(perimeter) or perimeter <= D(0):
        return _NUMERICAL, spacing, D(wp.inf)
    # The integral around the pole equals 2*pi*i times the residue.
    # Normalize its magnitude by the perimeter, separately from the
    # side ratios, to detect loss of single-valuedness.
    closure = D(2) * PI * wp.length(C(real, imag)) / perimeter
    error = D(0)
    for i in range(lane, n, wp.block_dim()):
        edge = wp.length(m.w[(i + 1) % n] - m.w[i])
        ratio = (edge / disk.ratio[i]) * (perimeter / disk.perimeter[0])
        if not wp.isfinite(ratio) or ratio <= D(0):
            error = D(wp.inf)
        else:
            error = wp.max(error, wp.abs(ratio - D(1)))
            # Half a step in log-gap coordinates damps sharp corners.
            disk.gap[i] = disk.gap[i] * wp.sqrt(ratio)
    worst = wp.tile_max(wp.tile(error))[0]
    if lane == 0:
        disk.iterations[0] = iteration + 1
        disk.error[0] = worst
    if not wp.isfinite(worst) or not wp.isfinite(closure):
        return _NUMERICAL, spacing, closure
    if worst <= tol and closure <= tol:
        # The oriented tangent is constant along an open side. Recover
        # the multiplier's phase from the first arc and its magnitude
        # from the integral already computed on that arc.
        valid = wp.int32(0)
        if lane == 0:
            mid = _arc_midpoint(m.z[0], m.z[1])
            tangent = mul(C(-mid[1], mid[0]), _product(m, mid, -1))
            c = div(m.w[1] - m.w[0], disk.ratio[0] * wp.normalize(tangent))
            if wp.isfinite(c) and wp.length_sq(c) > D(0):
                m.c[0] = c
                valid = 1
        if wp.tile_sum(wp.tile(valid))[0] == 1:
            return _SOLVED, spacing, closure
        return _NUMERICAL, spacing, closure
    if iteration + 1 < maxiter:
        if not tile_place_disk(m.z, disk.gap, lane):
            return _CROWDED, D(0), closure
        return _PENDING, spacing, closure
    return _NOT_CONVERGED, spacing, closure


@wp.func
def _report(work: CanonicalWork, lane: int, code: int, spacing: D, closure: D):
    if lane == 0:
        report = CanonicalDiagnostics()
        report.iterations = work.disk.iterations[0]
        report.error = work.disk.error[0]
        report.min_gap = spacing
        report.closure = closure
        report.code = code
        work.diagnostics[work.index] = report
        if code != _SOLVED:
            work.data.c[0] = C(D(wp.nan), D(wp.nan))


@wp.func
def tile_solve_canonical(work: CanonicalWork, lane: int, tol: D, maxiter: int):
    """Solve a bounded CCW polygon in one tile and return success to all lanes.

    Use HplBatch or ExterBatch to allocate work. All lanes must enter.
    On failure the multiplier is NaN and the map must not be queried.
    """
    if lane == 0:
        work.data.c[0] = C(D(wp.nan), D(wp.nan))
        work.disk.error[0] = D(wp.inf)
        work.disk.iterations[0] = 0
    code = wp.int32(_INVALID)
    spacing = D(0)
    closure = D(wp.nan)
    if tol > D(0) and wp.isfinite(tol) and maxiter > 0:
        if work.data.kind == HALF_PLANE:
            if tile_solve_disk(work.disk, lane, tol, maxiter):
                code, spacing = _normalize_hpl(work, lane)
            else:
                code = _NOT_CONVERGED
        elif work.data.kind == EXTERIOR:
            code = _begin_exterior(work, lane)
            if code == _PENDING:
                m = work.data
                n = m.z.shape[0]
                for iteration in range(maxiter):
                    # On the circle the double pole has unit magnitude. The same arc
                    # quadrature as for the disk therefore gives exterior side lengths.
                    for i in range(lane, n, wp.block_dim()):
                        j = (i + 1) % n
                        middle = _arc_midpoint(m.z[i], m.z[j])
                        left = dabsquad(m, m.z[i], middle, i)
                        length = left + dabsquad(m, m.z[j], middle, j)
                        work.disk.ratio[i] = length
                        # Store the arc midpoint and corresponding boundary image for
                        # the inverse ODE. Their ratio is invariant under complex scaling.
                        m.base[i] = middle
                        m.image[i] = m.w[i] + (m.w[j] - m.w[i]) * (left / length)
                    code, spacing, closure = _advance_exterior(work, lane, tol, iteration, maxiter)
                    if code != _PENDING:
                        break
    _report(work, lane, code, spacing, closure)
    # Make the multiplier and diagnostics visible to all lanes of a fused
    # solve-and-query kernel.
    return wp.tile_max(wp.tile(code))[0] == _SOLVED


@wp.kernel(enable_backward=False)
def _solve_kernel(works: wp.array[CanonicalWork], tol: D, maxiter: int, status: wp.array[bool]):
    instance, lane = wp.tid()
    success = tile_solve_canonical(works[instance], lane, tol, maxiter)
    if lane == 0:
        status[instance] = success


@wp.kernel(enable_backward=False)
def _finish_hpl(works: wp.array[CanonicalWork], solved: wp.array[bool], status: wp.array[bool]):
    instance, lane = wp.tid()
    work = works[instance]
    code = wp.int32(_NOT_CONVERGED)
    spacing = D(0)
    if solved[instance]:
        code, spacing = _normalize_hpl(work, lane)
    _report(work, lane, code, spacing, D(wp.nan))
    if lane == 0:
        status[instance] = code == _SOLVED


@wp.kernel(enable_backward=False)
def _start_exter(works: wp.array[CanonicalWork], status: wp.array[bool]):
    instance, lane = wp.tid()
    work = works[instance]
    code = _begin_exterior(work, lane)
    _report(work, lane, code, D(0), D(wp.inf))
    if lane == 0:
        status[instance] = False
        work.disk.active[0] = int(code == _PENDING)


@wp.kernel(enable_backward=False)
def _update_exter(works: wp.array[CanonicalWork], status: wp.array[bool], tol: D, iteration: int, maxiter: int):
    instance, lane = wp.tid()
    work = works[instance]
    disk = work.disk
    if disk.active[0] == 0:
        return
    for i in range(lane, disk.ratio.shape[0], wp.block_dim()):
        length = D(0)
        for q in range(work.data.q.shape[0]):
            length += disk.off_diagonal[q, i]
        disk.ratio[i] = length
    code, spacing, closure = _advance_exterior(work, lane, tol, iteration, maxiter)
    if code != _PENDING:
        _report(work, lane, code, spacing, closure)
        if lane == 0:
            status[instance] = code == _SOLVED
            disk.active[0] = 0


@wp.kernel(enable_backward=False)
def _exter_seeds(works: wp.array[CanonicalWork], status: wp.array[bool]):
    instance, i, lane = wp.tid()
    work = works[instance]
    m = work.data
    n = m.w.shape[0]
    if not status[instance] or i >= n:
        return
    # The distributed schedule pairs quadrature terms, so evaluate the
    # first half of each arc once at convergence for the inverse seeds.
    j = (i + 1) % n
    mid = _arc_midpoint(m.z[i], m.z[j])
    left = D(0)
    for q in range(m.q.shape[0]):
        left += tile_node(m, i, j, mid, q, lane)
    if lane == 0:
        m.base[i] = mid
        m.image[i] = m.w[i] + (m.w[j] - m.w[i]) * (left / work.disk.ratio[i])


class _CanonicalBatch:
    def __init__(self, vertices, order=12):
        self._disk = DiskBatch(vertices, order)
        self.device = self._disk.device
        self.diagnostics = wp.zeros(len(vertices), dtype=CanonicalDiagnostics, device=self.device)
        self.maps = []
        self._storage = []
        for i, disk in enumerate(self._disk._storage):
            n = disk.data.w.size
            m = MapData()
            m.tol = disk.data.tol
            m.kind = self._kind
            if self._kind == HALF_PLANE:
                m.w = disk.data.w
                m.beta = disk.data.beta
                m.z = wp.empty(n, dtype=C, device=self.device)
                m.c = wp.empty(1, dtype=C, device=self.device)
                m.q = wp.empty((order, 2 * n), dtype=D, device=self.device)
                m.base = disk.data.base
                m.image = disk.data.image
            else:
                m.w = wp.empty(n, dtype=C, device=self.device)
                m.beta = disk.data.beta
                m.z = disk.data.z
                m.c = disk.data.c
                m.q = disk.data.q
                m.base = wp.empty(n, dtype=C, device=self.device)
                m.image = wp.empty(n, dtype=C, device=self.device)
            work = CanonicalWork()
            work.data = m
            work.disk = disk
            work.index = i
            work.diagnostics = self.diagnostics
            self._storage.append(work)
            self.maps.append(m)
        self.work = wp.array(self._storage, dtype=CanonicalWork, device=self.device)
        self.status = wp.zeros(len(vertices), dtype=bool, device=self.device)

    def solve(self, tol=1e-8, maxiter=100, block_dim=128, *, distributed=False):
        """Recompute all maps and return one device boolean per polygon."""
        if not math.isfinite(tol) or tol <= 0 or maxiter < 1:
            raise ValueError("Require finite positive tolerance and a positive iteration count")
        if block_dim not in (32, 64, 128, 256, 512):
            raise ValueError("Choose a power-of-two block dimension from 32 to 512")
        if distributed:
            args = {"dim": len(self.maps), "block_dim": block_dim, "device": self.device}
            if self._kind == HALF_PLANE:
                solved = self._disk.solve(tol, maxiter, block_dim, distributed=True)
                wp.launch_tiled(_finish_hpl, inputs=[self.work, solved, self.status], **args)
            else:
                wp.launch_tiled(_start_exter, inputs=[self.work, self.status], **args)
                for iteration in range(maxiter):
                    self._disk._quadrature()
                    wp.launch_tiled(_update_exter, inputs=[self.work, self.status, tol, iteration, maxiter], **args)
                wp.launch_tiled(
                    _exter_seeds,
                    dim=(len(self.maps), self._disk._max_vertices),
                    inputs=[self.work, self.status],
                    block_dim=32,
                    device=self.device,
                )
            return self.status
        wp.launch_tiled(
            _solve_kernel,
            dim=len(self.maps),
            inputs=[self.work, tol, maxiter, self.status],
            block_dim=block_dim,
            device=self.device,
        )
        return self.status


class HplBatch(_CanonicalBatch):
    """Allocate upper half-plane maps for a list of bounded CCW Warp polygons."""

    _kind = HALF_PLANE


class ExterBatch(_CanonicalBatch):
    """Allocate exterior maps for a list of bounded CCW Warp polygons."""

    _kind = EXTERIOR
