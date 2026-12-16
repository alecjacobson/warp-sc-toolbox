"""Device-resident cross-ratio disk solves with one chart per diagonal."""

import math
import operator
from enum import IntEnum

import warp as wp

from .core import C, D, div, jacobi_column, turning_angle
from .crdisk import CrDiskData, _affine, _embed, _Parameters, _transforms, crossrat, crquad
from .crgeometry import _delaunay, _narrow_channel, _split_corners, _split_kernel, _triangulate


class CrDiskStatus(IntEnum):
    """Describe the last solve of a cross-ratio map."""

    SUCCESS = 0
    INVALID = 1
    SPLIT_SIZE = 2
    TRIANGULATION = 3
    NARROW_CHANNEL = 4
    NONFINITE = 5
    ITERATION_LIMIT = 6
    NORMALIZATION = 7


@wp.struct
class CrDiskWork:
    """Own one polygon and all chart buffers reused across solves."""

    vertices: wp.array[C]
    split: wp.array[C]
    stack: wp.array[int]
    ids: wp.array[int]
    triangles: wp.array[wp.vec3i]
    edges: wp.array[wp.vec2i]
    parameters: _Parameters
    off_diagonal: wp.array2d[D]
    x: wp.array[D]
    residual: wp.array[D]
    iterations: wp.array[int]
    error: wp.array[D]
    status: wp.array[int]


@wp.func
def _build_charts(work: CrDiskWork):
    m = work.parameters.data
    if _split_corners(work.vertices, work.split) != m.w.shape[0]:
        return 2
    if not _triangulate(m.w, work.stack, work.ids, work.triangles, work.edges):
        return 3
    if not _delaunay(m.w, work.triangles, work.edges, m.quads):
        return 3
    if _narrow_channel(m.w, work.edges):
        return 4
    return 0


@wp.func
def _iterate(work: CrDiskWork, lane: int, tol: D, maxiter: int):
    s = work.parameters
    m = s.data
    count = m.quads.shape[0]
    bad = wp.int32(0)
    winding = D(0)
    for k in range(lane, work.vertices.shape[0], wp.block_dim()):
        angle = turning_angle(work.vertices, k)
        if (
            not wp.isfinite(angle)
            or wp.abs(angle) >= D(1)
            or work.vertices[k] == work.vertices[(k + 1) % work.vertices.shape[0]]
        ):
            bad = 1
        winding += angle
    if wp.tile_max(wp.tile(bad))[0] != 0 or wp.abs(wp.tile_sum(wp.tile(winding))[0] + D(2)) > D(1e-9):
        return 1
    result = wp.int32(0)
    if lane == 0:
        result = _build_charts(work)
    code = wp.tile_max(wp.tile(result))[0]
    if code != 0:
        return code

    n = m.w.shape[0]
    for i in range(lane, n, wp.block_dim()):
        beta = turning_angle(m.w, i)
        if wp.abs(beta) >= D(1) or not wp.isfinite(beta) or m.w[i] == m.w[(i + 1) % n]:
            bad = 1
        m.beta[i] = beta
    if wp.tile_max(wp.tile(bad))[0] != 0:
        return 1
    for i in range(lane, n + 1, wp.block_dim()):
        jacobi_column(i, D(0), m.beta, D(0), m.qdat, work.off_diagonal)
    for k in range(lane, count, wp.block_dim()):
        v = m.quads[k]
        s.target[k] = crossrat(m.w[v[0]], m.w[v[1]], m.w[v[2]], m.w[v[3]])
        work.x[k] = wp.log(wp.length(s.target[k]))
        m.transform[k, 3] = C()
        if not wp.isfinite(work.x[k]):
            bad = 1
    if wp.tile_max(wp.tile(bad))[0] != 0:
        return 5

    for iteration in range(maxiter):
        # All chart embeddings use the same snapshot of the log ratios.
        for k in range(lane, count, wp.block_dim()):
            _embed(work.x, m.quads, k, m.z[k])
            if not wp.isfinite(m.z[k, m.quads[k][0]]):
                bad = 1
        if wp.tile_max(wp.tile(bad))[0] != 0:
            return 5
        for t in range(lane, count * 4, wp.block_dim()):
            k = t // 4
            j = t % 4
            index = m.quads[k][j]
            s.raw[k, j] = -crquad(m.z[k], m.beta, m.qdat, m.z[k, index], index)
            if not wp.isfinite(s.raw[k, j]):
                bad = 1
        if wp.tile_max(wp.tile(bad))[0] != 0:
            return 5
        residual = D(0)
        for k in range(lane, count, wp.block_dim()):
            ratio = crossrat(s.raw[k, 0], s.raw[k, 1], s.raw[k, 2], s.raw[k, 3])
            s.error[k] = wp.length(ratio - s.target[k])
            r = wp.log(wp.length(div(ratio, s.target[k])))
            if not wp.isfinite(r):
                residual = D(wp.inf)
            residual = wp.max(residual, wp.abs(r))
            work.residual[k] = r
        error = wp.tile_max(wp.tile(residual))[0]
        if lane == 0:
            work.iterations[0] = iteration + 1
            work.error[0] = error
        if not wp.isfinite(error):
            return 5
        if error <= tol:
            if lane == 0 and (not _affine(s) or not _transforms(m)):
                result = 7
            return wp.tile_max(wp.tile(result))[0]
        # Logarithmic gap correction using the identity as a Jacobian estimate.
        for k in range(lane, count, wp.block_dim()):
            work.x[k] -= work.residual[k]
            if not wp.isfinite(work.x[k]):
                bad = 1
        if wp.tile_max(wp.tile(bad))[0] != 0:
            return 5
    return 6


@wp.func
def tile_solve_crdisk(work: CrDiskWork, lane: int, tol: D, maxiter: int):
    """Solve one cross-ratio map using all lanes and return a uniform success flag."""
    if lane == 0:
        work.iterations[0] = 0
        work.error[0] = D(wp.inf)
    code = _iterate(work, lane, tol, maxiter)
    if lane == 0:
        work.status[0] = code
    if code != 0:
        m = work.parameters.data
        for i in range(lane, m.quads.shape[0], wp.block_dim()):
            m.aff[i, 0] = C(D(wp.nan))
            m.transform[i, 3] = C(D(wp.nan))
    return code == 0


@wp.kernel(enable_backward=False)
def _solve_kernel(works: wp.array[CrDiskWork], tol: D, maxiter: int, status: wp.array[bool]):
    instance, lane = wp.tid()
    ok = tile_solve_crdisk(works[instance], lane, tol, maxiter)
    if lane == 0:
        status[instance] = ok


class CrDiskBatch:
    """Allocate cross-ratio charts and scratch space for bounded CCW polygons.

    Pass split_sizes to specify vertex counts after acute-corner insertion.
    Otherwise allocation reads a count from each polygon. Solving rebuilds
    the triangulation on device and rejects changed split counts.
    """

    def __init__(self, vertices, order=10, *, split_sizes=None):
        order = operator.index(order)
        if not vertices or order < 4:
            raise ValueError("Provide at least one polygon and an order of at least 4")
        if split_sizes is not None and len(split_sizes) != len(vertices):
            raise ValueError("Provide one split vertex count per polygon")
        self.maps = []
        self.workspace = []
        device = vertices[0].device
        for index, polygon in enumerate(vertices):
            if polygon.dtype != C or polygon.ndim != 1:
                raise TypeError("Expected flat Warp vec2d arrays")
            if polygon.size < 4 or polygon.device != device:
                raise ValueError("Each polygon needs at least four vertices on one common device")
            w = CrDiskWork()
            w.vertices = polygon
            w.split = wp.empty(3 * polygon.size, dtype=C, device=device)
            if split_sizes is None:
                count = wp.empty(1, dtype=int, device=device)
                wp.launch(_split_kernel, 1, [polygon, w.split, count], device=device)
                n = int(count.numpy()[0])
            else:
                n = operator.index(split_sizes[index])
            if not polygon.size <= n <= 3 * polygon.size or (n - polygon.size) % 2:
                raise ValueError("A split adds two vertices for each acute corner")
            size = n - 3
            w.stack = wp.empty(4 * n, dtype=int, device=device)
            w.ids = wp.empty(n, dtype=int, device=device)
            w.triangles = wp.empty(n - 2, dtype=wp.vec3i, device=device)
            w.edges = wp.empty(size, dtype=wp.vec2i, device=device)
            w.off_diagonal = wp.empty((order, n + 1), dtype=D, device=device)
            m = CrDiskData()
            m.w = w.split[:n]
            m.beta = wp.empty(n, dtype=D, device=device)
            m.quads = wp.empty(size, dtype=wp.vec4i, device=device)
            m.qdat = wp.empty((order, 2 * n + 2), dtype=D, device=device)
            m.z = wp.empty((size, n), dtype=C, device=device)
            m.aff = wp.empty((size, 2), dtype=C, device=device)
            m.transform = wp.empty((size, 4), dtype=C, device=device)
            s = _Parameters()
            s.data = m
            s.target = wp.empty(size, dtype=C, device=device)
            s.raw = wp.empty((size, 4), dtype=C, device=device)
            s.error = wp.empty(size, dtype=D, device=device)
            w.parameters = s
            w.x = wp.empty(size, dtype=D, device=device)
            w.residual = wp.empty_like(w.x)
            w.iterations = wp.empty(1, dtype=int, device=device)
            w.error = wp.empty(1, dtype=D, device=device)
            w.status = wp.empty(1, dtype=int, device=device)
            self.maps.append(m)
            self.workspace.append(w)
        self.work = wp.array(self.workspace, dtype=CrDiskWork, device=device)
        self.status = wp.zeros(len(vertices), dtype=bool, device=device)

    def solve(self, tol=1e-10, maxiter=100, block_dim=128):
        """Recompute all charts and return the device array of per-polygon success flags."""
        if not math.isfinite(tol) or tol <= 0 or maxiter < 1 or block_dim not in (32, 64, 128, 256, 512):
            raise ValueError("Expected positive tolerance and iteration count and 32–512 power-of-two lanes")
        wp.launch_tiled(
            _solve_kernel,
            dim=len(self.maps),
            inputs=[self.work, tol, maxiter, self.status],
            block_dim=block_dim,
            device=self.work.device,
        )
        return self.status
