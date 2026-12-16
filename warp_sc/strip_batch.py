"""Cooperative strip and rectangle solves for finite, counterclockwise polygons."""

import math
from numbers import Integral, Real

import warp as wp

from .batch import DiskBatch, DiskWork, tile_solve_disk
from .core import EPS, PI, C, D, cexp, clog, div, mul
from .elliptic import ellipkkp
from .strip import StripData, _rect_prevertex, _strip_log_factor

_SOLVED = wp.constant(0)
_INVALID = wp.constant(1)
_NOT_CONVERGED = wp.constant(2)
_CROWDED = wp.constant(3)
_NUMERICAL = wp.constant(4)


@wp.struct
class StripDiagnostics:
    """Report parameter convergence and the smallest finite canonical boundary gap."""

    code: int
    iterations: int
    error: D
    min_gap: D


@wp.struct
class StripWork:
    """Bind one input polygon to its disk workspace and output StripData."""

    vertices: wp.array[C]
    first: int
    inserted: int
    disk: DiskWork
    data: StripData
    diagnostics: wp.array[StripDiagnostics]
    index: int


@wp.func
def _prepare_vertices(work: StripWork, lane: int):
    # Mirror the direct strip indexing for short boundary chains. Insert a
    # midpoint, then another midpoint on its right when a second is needed.
    src = work.vertices
    dst = work.data.w
    n = src.shape[0]
    first = work.first
    for i in range(lane, dst.shape[0], wp.block_dim()):
        if i == 0:
            dst[i] = src[first]
        elif i <= work.inserted:
            right = src[(first + 1) % n]
            mid = (src[first] + right) * D(0.5)
            if i == 2:
                mid = (mid + right) * D(0.5)
            dst[i] = mid
        elif i >= n + work.inserted:
            dst[i] = (src[(first + n - 1) % n] + src[first]) * D(0.5)
        else:
            dst[i] = src[(first + i - work.inserted) % n]


@wp.func
def _normalize(work: StripWork, lane: int):
    disk = work.disk.data
    s = work.data
    n = s.z.shape[0]
    # Map disk prevertices A, B, D to 0, 1, infinity in the half-plane.
    # For a strip, B is the first finite lower vertex. For a rectangle,
    # A B C D are the requested corners in counterclockwise order.
    b = wp.where(s.rectangle, s.indices[1], 1)
    d = wp.where(s.rectangle, s.indices[3], s.indices[1])
    a_disk = disk.z[0]
    b_disk = disk.z[b]
    d_disk = disk.z[d]
    scale = div(b_disk - d_disk, b_disk - a_disk)
    length = D(0)
    k = D(0)
    kp = D(0)
    t = D(0)
    complement = D(0)
    c_disk = C()
    if s.rectangle:
        # Send the four half-plane images to 1, R, -R, -1. With
        # t^2 = 1/X(C), R=(1+t)/(1-t). Ptolemy's identity gives
        # 1-t^2 from positive chord lengths even when t rounds to 1.
        c_disk = disk.z[s.indices[2]]
        product = wp.length(c_disk - a_disk) * wp.length(b_disk - d_disk)
        t = wp.sqrt(wp.length(b_disk - a_disk) * wp.length(c_disk - d_disk) / product)
        complement = wp.length(c_disk - b_disk) * wp.length(d_disk - a_disk) / product
        if t < D(0.5):
            length = wp.log((D(1) + t) / (D(1) - t)) / PI
        else:
            length = (D(2) * wp.log(D(1) + t) - wp.log(complement)) / PI
        if not wp.isfinite(length) or length <= D(0):
            return _CROWDED, D(0)
        scale *= t
        k, kp = ellipkkp(length)
        if not wp.isfinite(k + kp):
            return _NUMERICAL, D(0)
    if lane == 0:
        s.periods[0] = wp.vec3d(length, k, kp)

    # Also transform the disk center and chain its derivative through
    # the inverse change of variables to determine the complex multiplier.
    center = mul(scale, div(a_disk, d_disk))
    slope = mul(center, div(a_disk - d_disk, mul(a_disk, d_disk)))
    if s.rectangle:
        one = C(D(1), D(0))
        slope = div(D(2) * slope, one - mul(center, center))
        center = div(one + center, one - center)
    else:
        slope = div(slope, center)
    if not wp.isfinite(center) or center[1] <= D(0):
        return _CROWDED, D(0)
    slope = slope / PI
    center = clog(center) / PI

    # On the circle, the sign of the real cross ratio follows from
    # cyclic order. Chord lengths avoid subtracting nearby arguments.
    magnitude = wp.length(scale)
    bad = wp.int32(0)
    for i in range(lane, n, wp.block_dim()):
        p = C()
        numerator = magnitude * wp.length(disk.z[i] - a_disk)
        denominator = wp.length(disk.z[i] - d_disk)
        if s.rectangle:
            if i == b:
                p = C(length, D(0))
            elif i == s.indices[2]:
                p = C(length, D(1))
            elif i == d:
                p = C(D(0), D(1))
            elif i != 0:
                ratio = wp.max(EPS, wp.abs(denominator - numerator) / (denominator + numerator))
                upper = numerator > denominator
                if ratio < D(0.5) and i < d:
                    # The two products above can agree to nearly all
                    # digits. Use Ptolemy to evaluate 1-t*X from B,
                    # or 1-1/(t*X) from C, starting with 1-t.
                    delta = complement / (D(1) + t)
                    span = wp.length(a_disk - d_disk)
                    if i < s.indices[2]:
                        offset = t * span * wp.length(disk.z[i] - b_disk) / (wp.length(b_disk - a_disk) * denominator)
                        delta += wp.where(i < b, offset, -offset)
                        upper = delta < D(0)
                    else:
                        product_cd = wp.length(c_disk - d_disk) * wp.length(disk.z[i] - a_disk)
                        delta += t * span * wp.length(disk.z[i] - c_disk) / product_cd
                        upper = True
                    # A midpoint on BC maps to strip infinity relative
                    # to the far end at x=length. Scale its floor by 1/R.
                    floor = EPS * complement / ((D(1) + t) * (D(1) + t))
                    ratio = wp.max(floor, wp.abs(delta) / (D(2) - delta))
                x = -wp.log(ratio) / PI
                p = C(wp.where(i < d, x, -x), wp.where(upper, D(1), D(0)))
            r = _rect_prevertex(p, length, k, kp)
            s.rect_z[i] = r
            if not wp.isfinite(p) or not wp.isfinite(r):
                bad = 1
        elif i == 0:
            p = C(-D(wp.inf), D(0))
        elif i == d:
            p = C(D(wp.inf), D(0))
        elif i != b:
            p = C(wp.log(numerator / denominator) / PI, wp.where(i < d, D(0), D(1)))
            if not wp.isfinite(p):
                bad = 1
        s.z[i] = p
    if wp.tile_max(wp.tile(bad))[0] != 0:
        return _NUMERICAL, D(0)

    log_sum = C()
    smallest = D(wp.inf)
    strip_gap = D(wp.inf)
    for i in range(lane, n, wp.block_dim()):
        j = (i + 1) % n
        if s.rectangle:
            # The elliptic transform compresses distances near the corners.
            # Keep the integration anchors separated in strip space too.
            strip_gap = wp.min(strip_gap, wp.length(s.z[j] - s.z[i]))
            edge = s.rect_z[j] - s.rect_z[i]
            gap = edge[1]
            if i >= d:
                gap = edge[0]
            elif i >= s.indices[2]:
                gap = -edge[1]
            elif i >= b:
                gap = -edge[0]
            smallest = wp.min(smallest, gap)
        elif wp.isfinite(s.z[i]) and wp.isfinite(s.z[j]):
            delta = s.z[j][0] - s.z[i][0]
            smallest = wp.min(smallest, wp.where(i < d, delta, -delta))
        if wp.isfinite(s.z[i]) and s.beta[i] != D(0):
            log_sum += s.beta[i] * _strip_log_factor(center - s.z[i], s.z[i][1] != D(0))

    spacing = wp.tile_min(wp.tile(smallest))[0]
    if spacing <= wp.max(D(16) * EPS * wp.max(D(1), k + kp), D(2) * s.tol):
        return _CROWDED, spacing
    if s.rectangle and wp.tile_min(wp.tile(strip_gap))[0] <= D(2) * s.tol:
        return _CROWDED, spacing
    real = wp.tile_sum(wp.tile(log_sum[0]))[0]
    imag = wp.tile_sum(wp.tile(log_sum[1]))[0]
    exponent = C(real, imag)
    if not s.rectangle:
        exponent += center * (PI * D(0.5) * (s.beta[0] - s.beta[d]))
    multiplier = div(disk.c[0], mul(slope, cexp(exponent)))
    if not wp.isfinite(multiplier) or wp.length_sq(multiplier) == D(0):
        return _NUMERICAL, spacing
    if lane == 0:
        s.constant[0] = multiplier
    return _SOLVED, spacing


@wp.func
def _finish(work: StripWork, lane: int, solved: bool):
    code = wp.where(work.disk.iterations[0] == 0, _INVALID, _NOT_CONVERGED)
    spacing = D(0)
    if solved:
        code, spacing = _normalize(work, lane)
    if lane == 0:
        report = StripDiagnostics()
        report.code = code
        report.iterations = work.disk.iterations[0]
        report.error = work.disk.error[0]
        report.min_gap = spacing
        work.diagnostics[work.index] = report
        if code != _SOLVED:
            work.data.constant[0] = C(D(wp.nan))
            work.data.periods[0] = wp.vec3d(D(wp.nan))
    return wp.tile_max(wp.tile(code))[0] == _SOLVED


@wp.func
def tile_solve_strip(work: StripWork, lane: int, tol: D, maxiter: int):
    """Solve one strip or rectangle map in a tile and return success on all lanes.

    All lanes must enter. Pass the last index from wp.tid() as lane.
    Query work.data only on success. A failed solve sets its multiplier to NaN.
    """
    _prepare_vertices(work, lane)
    if lane == 0:
        work.disk.iterations[0] = 0
        work.disk.error[0] = D(wp.inf)
    # Synchronize the new vertex order before the disk solve reads neighbors.
    valid = wp.tile_min(wp.tile(int(tol > D(0) and wp.isfinite(tol) and maxiter > 0)))[0]
    solved = False
    if valid != 0:
        solved = tile_solve_disk(work.disk, lane, tol, maxiter)
    return _finish(work, lane, solved)


@wp.kernel(enable_backward=False)
def _solve_kernel(works: wp.array[StripWork], tol: D, maxiter: int, status: wp.array[bool]):
    instance, lane = wp.tid()
    solved = tile_solve_strip(works[instance], lane, tol, maxiter)
    if lane == 0:
        status[instance] = solved


@wp.kernel(enable_backward=False)
def _prepare_kernel(works: wp.array[StripWork]):
    instance, lane = wp.tid()
    _prepare_vertices(works[instance], lane)


@wp.kernel(enable_backward=False)
def _finish_kernel(works: wp.array[StripWork], solved: wp.array[bool], status: wp.array[bool]):
    instance, lane = wp.tid()
    success = _finish(works[instance], lane, solved[instance])
    if lane == 0:
        status[instance] = success


def _layout(n, labels, rectangle):
    count = 4 if rectangle else 2
    if len(labels) != count or any(
        isinstance(i, bool) or not isinstance(i, Real) or not 1 <= i <= n or i != int(i) for i in labels
    ):
        raise ValueError(f"Expected {count} one-based indices in the polygon")
    first = int(labels[0]) - 1
    positions = [(int(i) - 1 - first) % n for i in labels]
    if positions != sorted(set(positions)):
        raise ValueError("Indices must be distinct and in counterclockwise order")
    if rectangle:
        return first, 0, n, wp.vec4i(*positions)

    # Match scfix's strip normalization for adjacent and nearly adjacent ends.
    end = positions[1]
    if end < 3 and end < n - 2:
        first = int(labels[1]) - 1
        end = n - end
    inserted = max(0, 3 - end)
    size = n + inserted + int(end == n - 1)
    return first, inserted, size, wp.vec4i(0, end + inserted, 0, 0)


class _StripBatch:
    def __init__(self, vertices, labels, order, rectangle):
        if not vertices or len(labels) != len(vertices):
            raise ValueError("Supply one tuple of indices per polygon")
        if not isinstance(order, Integral) or order < 4:
            raise ValueError("Require an integer quadrature order of at least four")
        if any(not isinstance(p, wp.array) or p.dtype != C or p.ndim != 1 for p in vertices):
            raise TypeError("Expected flat Warp vec2d arrays")
        self.device = vertices[0].device
        if any(p.device != self.device or p.size < (4 if rectangle else 3) for p in vertices):
            raise ValueError("Use polygons of sufficient size on the same device")
        layouts = [_layout(p.size, indices, rectangle) for p, indices in zip(vertices, labels, strict=True)]
        normalized = [wp.empty(size, dtype=C, device=self.device) for _, _, size, _ in layouts]
        self._disk = DiskBatch(normalized, int(order))
        if rectangle:
            for disk in self._disk._storage:
                disk._balance = True
            self._disk.work.assign(self._disk._storage)
        self.diagnostics = wp.zeros(len(vertices), dtype=StripDiagnostics, device=self.device)
        self.status = wp.zeros(len(vertices), dtype=bool, device=self.device)
        self.maps = []
        self._storage = []
        for i, (first, inserted, n, indices) in enumerate(layouts):
            disk = self._disk._storage[i]
            s = StripData()
            s.w = disk.data.w
            s.z = wp.empty(n, dtype=C, device=self.device)
            s.rect_z = wp.empty(n if rectangle else 0, dtype=C, device=self.device)
            s.periods = wp.empty(1, dtype=wp.vec3d, device=self.device)
            s.beta = disk.data.beta
            s.qdat = disk.data.q
            s.constant = wp.empty(1, dtype=C, device=self.device)
            s.rectangle = rectangle
            s.indices = indices
            s.tol = disk.data.tol
            s._batch_rectangle = rectangle
            work = StripWork()
            work.vertices = vertices[i]
            work.first = first
            work.inserted = inserted
            work.disk = disk
            work.data = s
            work.diagnostics = self.diagnostics
            work.index = i
            self.maps.append(s)
            self._storage.append(work)
        self.work = wp.array(self._storage, dtype=StripWork, device=self.device)

    def solve(self, tol=1e-8, maxiter=100, block_dim=128, *, distributed=False):
        """Refresh all maps from the original input arrays and return device success flags.

        The stopping tolerance bounds the normalized disk side-ratio error.
        With distributed=True, spread disk quadrature over multiple blocks.
        Reuse the input arrays and keep this batch alive during graph replay.
        """
        if not math.isfinite(tol) or tol <= 0 or not isinstance(maxiter, Integral) or maxiter <= 0:
            raise ValueError("Require positive finite tolerance and a positive integer iteration limit")
        if block_dim not in (32, 64, 128, 256, 512):
            raise ValueError("Choose a power-of-two block dimension from 32 to 512")
        args = {"dim": len(self.maps), "block_dim": block_dim, "device": self.device}
        if distributed:
            wp.launch_tiled(_prepare_kernel, inputs=[self.work], **args)
            solved = self._disk.solve(tol, maxiter, block_dim, distributed=True)
            wp.launch_tiled(_finish_kernel, inputs=[self.work, solved, self.status], **args)
        else:
            wp.launch_tiled(_solve_kernel, inputs=[self.work, tol, maxiter, self.status], **args)
        return self.status


class StripBatch(_StripBatch):
    """Allocate strip maps for bounded CCW polygons and one pair of one-based ends per polygon."""

    def __init__(self, vertices, ends, order=12):
        super().__init__(vertices, ends, order, False)


class RectBatch(_StripBatch):
    """Allocate rectangle maps for bounded CCW polygons and four cyclic one-based corners per polygon."""

    def __init__(self, vertices, corners, order=12):
        super().__init__(vertices, corners, order, True)

    def solve_channel(self, tol=1e-9, maxiter=60):
        """Solve long channels directly in the strip and return device success flags.

        The first two corners bound one long chain. The third and fourth
        bound the other. Each end joining the chains must be a single edge.
        The chains may have different numbers of samples.

        The stopping tolerance bounds the largest relative edge mismatch,
        including the two ends. Check status before using a map. This
        forward-only iteration supports CUDA graph replay with the original
        vertex buffers. Use solve() for rectangles with subdivided ends.
        """
        from .channel import solve_channel

        if not math.isfinite(tol) or tol <= 0 or not isinstance(maxiter, Integral) or maxiter <= 0:
            raise ValueError("Require positive finite tolerance and a positive integer iteration limit")
        for s in self.maps:
            if s.indices[2] != s.indices[1] + 1 or s.indices[3] != s.w.size - 1:
                raise ValueError("Channel ends from corner 2 to 3 and 4 to 1 must each be a single edge")
        return solve_channel(self, float(tol), int(maxiter))
