"""Cooperative disk solves with linear workspace and no host convergence checks."""

import math

import warp as wp

from .batch_expansion import GROUP, GROUP_THRESHOLD, edge_nodes, group_moments, tile_edge_nodes, tile_group_moments
from .batch_finalize import tile_finalize_disk
from .batch_node import node
from .batch_place import tile_place_disk
from .canonical import DISK, MapData, _arc_midpoint, dabsquad
from .core import PI, C, D, jacobi_column, turning_angle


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
    _balance: bool


@wp.func
def _tile_initialize(work: DiskWork, lane: int):
    m = work.data
    n = m.w.shape[0]
    size = wp.block_dim()
    perimeter = D(0.0)
    exponent = D(0.0)
    invalid = wp.int32(0)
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
    perimeter_sum = wp.tile_sum(wp.tile(perimeter))[0]
    if lane == 0:
        work.perimeter[0] = perimeter_sum
    return True


@wp.func
def _tile_update(work: DiskWork, lane: int, iteration: int):
    m = work.data
    n = m.w.shape[0]
    size = wp.block_dim()
    perimeter_sum = work.perimeter[0]
    # Compare normalized side lengths. A common scale is absorbed
    # into the complex multiplier once the ratios have converged.
    lengths = D(0.0)
    harmonic = C()
    for i in range(lane, n, size):
        j = (i + 1) % n
        edge = work.ratio[i]
        lengths += edge
        work.ratio[i] = wp.length(m.w[j] - m.w[i]) / edge
        if work._balance:
            # Integrate log stretch against cos and sin on each disk arc.
            # A uniform scale integrates to zero around the full boundary.
            harmonic += (m.z[j] - m.z[i]) * wp.log(work.ratio[i])
    if work._balance:
        re = wp.tile_sum(wp.tile(harmonic[1]))[0]
        im = wp.tile_sum(wp.tile(harmonic[0]))[0]
        harmonic = C(re, -im) / PI
    mapped = wp.tile_sum(wp.tile(lengths))[0]
    local_error = D(0.0)
    for i in range(lane, n, size):
        ratio = work.ratio[i] * mapped / perimeter_sum
        if not wp.isfinite(ratio) or ratio <= D(0.0):
            local_error = D(wp.inf)
        else:
            local_error = wp.max(local_error, wp.abs(ratio - D(1.0)))
            if work._balance:
                # The first Fourier modes move the disk origin. Project
                # them out of the update, never out of the error check.
                mid = (m.z[i] + m.z[(i + 1) % n]) * D(0.5)
                ratio *= wp.exp(-wp.dot(mid, harmonic))
            work.gap[i] = work.gap[i] * ratio
    error = wp.tile_max(wp.tile(local_error))[0]
    if lane == 0:
        work.error[0] = error
        work.iterations[0] = iteration + 1
    return error


@wp.func
def _node_pair(m: MapData, i: int, q: int):
    j = (i + 1) % m.w.shape[0]
    mid = _arc_midpoint(m.z[i], m.z[j])
    return node(m, i, j, mid, q, 0, 1) + node(m, j, i, mid, q, 0, 1)


@wp.func
def _sum_edges(work: DiskWork, lane: int):
    for i in range(lane, work.gap.shape[0], wp.block_dim()):
        total = D(0.0)
        for q in range(work.data.q.shape[0]):
            total += work.off_diagonal[q, i]
        work.ratio[i] = total


@wp.func
def _tile_quadrature(work: DiskWork, lane: int):
    """Integrate all edges, reusing the Jacobi scratch for parallel quadrature."""
    m = work.data
    n = m.w.shape[0]
    order = m.q.shape[0]
    if wp.block_dim() == 1 and n < 32:
        # With a single CPU lane, short edges cost less as complete integrals.
        for i in range(n):
            j = (i + 1) % n
            mid = _arc_midpoint(m.z[i], m.z[j])
            work.ratio[i] = dabsquad(m, m.z[i], mid, i) + dabsquad(m, m.z[j], mid, j)
        return True
    if n < 128 and wp.block_dim() > 1:
        # Many lanes would be idle if each owned a whole short edge.
        invalid = wp.int32(0)
        for task in range(lane, order * n, wp.block_dim()):
            q = task // n
            i = task % n
            value = _node_pair(m, i, q)
            work.off_diagonal[q, i] = value
            if not wp.isfinite(value):
                invalid = 1
        # Synchronize row writes before other lanes sum over q.
        if wp.tile_max(wp.tile(invalid))[0] != 0:
            return False
    else:
        if n >= GROUP_THRESHOLD:
            invalid_group = wp.int32(0)
            for block in range(lane, n // GROUP, wp.block_dim()):
                start = block * GROUP
                group_moments(m, start, 0, 1, work.ratio)
                if not wp.isfinite(work.ratio[start]):
                    invalid_group = 1
            if wp.tile_max(wp.tile(invalid_group))[0] != 0:
                return False
        # Each lane owns an entire expansion and all its quadrature nodes.
        completed = wp.int32(0)
        for i in range(lane, n, wp.block_dim()):
            j = (i + 1) % n
            mid = _arc_midpoint(m.z[i], m.z[j])
            edge_nodes(m, i, j, mid, 0, 1, work.off_diagonal, work.ratio)
            completed += 1
        # All group reads must finish before _sum_edges overwrites ratio.
        if n >= GROUP_THRESHOLD and wp.tile_sum(wp.tile(completed))[0] != n:
            return False
    _sum_edges(work, lane)
    return True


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
    for i in range(lane, n + 1, wp.block_dim()):
        jacobi_column(i, D(0), m.beta, D(0), m.q, work.off_diagonal)
    for iteration in range(maxiter):
        if not tile_place_disk(work.data.z, work.gap, lane):
            return False
        if not _tile_quadrature(work, lane):
            return False
        error = _tile_update(work, lane, iteration)
        if error <= tol:
            return tile_finalize_disk(work.data, lane)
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
        valid = tile_place_disk(work.data.z, work.gap, lane)
    if lane == 0:
        status[instance] = False
        work.active[0] = int(valid)


@wp.kernel(enable_backward=False)
def _rules(works: wp.array[DiskWork]):
    instance, i = wp.tid()
    work = works[instance]
    m = work.data
    if work.active[0] != 0 and i <= m.w.shape[0]:
        jacobi_column(i, D(0), m.beta, D(0), m.q, work.off_diagonal)


@wp.kernel(enable_backward=False)
def _packed_nodes(works: wp.array[DiskWork]):
    instance, q, i = wp.tid()
    work = works[instance]
    m = work.data
    if work.active[0] == 0 or i >= m.w.shape[0]:
        return
    work.off_diagonal[q, i] = _node_pair(m, i, q)


@wp.kernel(enable_backward=False)
def _nodes(works: wp.array[DiskWork]):
    instance, q, i, lane = wp.tid()
    work = works[instance]
    m = work.data
    if work.active[0] == 0 or i >= m.w.shape[0]:
        return
    j = (i + 1) % m.w.shape[0]
    mid = _arc_midpoint(m.z[i], m.z[j])
    # Each quadrature row owns a block even when an arc needs subdivision.
    value = node(m, i, j, mid, q, lane, wp.block_dim(), True) + node(m, j, i, mid, q, lane, wp.block_dim(), True)
    if lane == 0:
        work.off_diagonal[q, i] = value


@wp.kernel(enable_backward=False)
def _groups(works: wp.array[DiskWork]):
    instance, group, lane = wp.tid()
    work = works[instance]
    start = group * GROUP
    if work.active[0] == 0 or work.data.z.shape[0] < GROUP_THRESHOLD or start + GROUP > work.data.z.shape[0]:
        return
    tile_group_moments(work.data, start, lane, work.ratio)


@wp.kernel(enable_backward=False)
def _edges(works: wp.array[DiskWork]):
    instance, i, lane = wp.tid()
    work = works[instance]
    m = work.data
    if work.active[0] == 0 or i >= m.w.shape[0]:
        return
    j = (i + 1) % m.w.shape[0]
    mid = _arc_midpoint(m.z[i], m.z[j])
    tile_edge_nodes(m, i, j, mid, lane, work.off_diagonal, work.ratio)


@wp.kernel(enable_backward=False)
def _advance(works: wp.array[DiskWork], tol: D, iteration: int, status: wp.array[bool]):
    instance, lane = wp.tid()
    work = works[instance]
    if work.active[0] == 0:
        return
    _sum_edges(work, lane)
    error = _tile_update(work, lane, iteration)
    keep_going = wp.bool(False)
    if error <= tol:
        valid = tile_finalize_disk(work.data, lane)
        if lane == 0:
            status[instance] = valid
    elif wp.isfinite(error):
        keep_going = tile_place_disk(work.data.z, work.gap, lane)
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
            w._balance = False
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

    def _initialize(self, block_dim):
        wp.launch_tiled(
            _start, dim=len(self.maps), inputs=[self.work, self.status], block_dim=block_dim, device=self.device
        )
        wp.launch(_rules, dim=(len(self.maps), self._max_vertices + 1), inputs=[self.work], device=self.device)

    def _quadrature(self):
        count = len(self.maps)
        n = self._max_vertices
        if n >= GROUP_THRESHOLD:
            wp.launch_tiled(_groups, dim=(count, n // GROUP), inputs=[self.work], block_dim=128, device=self.device)
        if n >= 128:
            wp.launch_tiled(_edges, dim=(count, n), inputs=[self.work], block_dim=32, device=self.device)
        elif count * n >= 512 or self.device.is_cpu:
            # With enough independent short sums, assign one thread to each.
            wp.launch(_packed_nodes, dim=(count, self._order, n), inputs=[self.work], device=self.device)
        else:
            wp.launch_tiled(_nodes, dim=(count, self._order, n), inputs=[self.work], block_dim=32, device=self.device)

    def solve(self, tol=1.0e-8, maxiter=100, block_dim=128, *, distributed=False):
        """Solve the batch and return device flags indicating which maps converged.

        With distributed=True, use separate kernels for the quadrature rules,
        side integrals and updates. Large edges share FP64 log expansions only
        when the far-source separation bounds hold. Crowded arcs retain
        adaptive direct quadrature. With distributed=False, call tile_solve_disk
        in one block per polygon. Check status before using the maps.
        """
        if tol <= 0 or not math.isfinite(tol) or maxiter <= 0:
            raise ValueError("Require positive finite tolerance and iteration count")
        if block_dim not in (32, 64, 128, 256, 512):
            raise ValueError("Choose a power-of-two block dimension from 32 to 512")
        if distributed:
            # Graph-capturable schedule with device-side early exit. Reuse the
            # Jacobi temporary as quadrature-node storage between iterations.
            args = {"dim": len(self.maps), "block_dim": block_dim, "device": self.device}
            self._initialize(block_dim)
            for iteration in range(maxiter):
                self._quadrature()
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
