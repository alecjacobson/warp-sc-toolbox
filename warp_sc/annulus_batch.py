"""Solve bounded annulus maps with one cooperative Warp tile per pair."""

import math

import warp as wp

from .annulus import AnnulusData, _residual_component, _seed, _Theta, _transform
from .core import EPS, C, D, inside, jacobi_column, turning_angle
from .solve import linear_solve

_SOLVED = wp.constant(0)
_INVALID = wp.constant(1)
_LIMIT = wp.constant(2)
_CROWDED = wp.constant(3)
_NUMERICAL = wp.constant(4)
_STALLED = wp.constant(5)
_MIN_GAP = wp.constant(D(32.0 * 2.220446049250313e-16))


@wp.struct
class AnnulusDiagnostics:
    """Report termination, accepted Newton steps, residual norm and minimum chord."""

    code: int
    iterations: int
    error: D
    min_gap: D


@wp.struct
class AnnulusWork:
    """Bind two input polygons, a solved annulus and its reusable Newton workspace."""

    outer: wp.array[C]
    inner: wp.array[C]
    data: AnnulusData
    off_diagonal: wp.array2d[D]
    x: wp.array[D]
    residual: wp.array[D]
    delta: wp.array[D]
    jacobian: wp.array2d[D]
    trial: wp.array2d[D]
    prevertex: wp.array2d[C]
    phi: wp.array2d[D]
    theta: wp.array2d[_Theta]
    powers: wp.array2d[D]
    diagnostics: wp.array[AnnulusDiagnostics]
    index: int


@wp.func
def _next(i: int, m: int, total: int):
    if i == m - 1:
        return 0
    if i == total - 1:
        return m
    return i + 1


@wp.func
def _side(a: C, b: C, c: C):
    u = b - a
    v = c - a
    return u[0] * v[1] - u[1] * v[0]


@wp.func
def _intersect(a: C, b: C, c: C, d: C):
    # Include contacts and collinear overlap. Adjacent sides are skipped.
    for axis in range(2):
        if wp.max(a[axis], b[axis]) < wp.min(c[axis], d[axis]) or wp.max(c[axis], d[axis]) < wp.min(a[axis], b[axis]):
            return False
    p = _side(a, b, c)
    q = _side(a, b, d)
    r = _side(c, d, a)
    s = _side(c, d, b)
    return wp.min(p, q) <= D(0) and wp.max(p, q) >= D(0) and wp.min(r, s) <= D(0) and wp.max(r, s) >= D(0)


@wp.func
def _initialize(work: AnnulusWork, lane: int):
    data = work.data
    size = data.vertex.shape[0]
    invalid = wp.int32(0)
    for boundary in range(2):
        w = work.outer
        start = wp.int32(0)
        if boundary == 1:
            w = work.inner
            start = data.m
        winding = D(0)
        for i in range(lane, w.shape[0], wp.block_dim()):
            beta = turning_angle(w, i)
            length = wp.length(w[i] - w[(i + 1) % w.shape[0]])
            if not wp.isfinite(length) or length <= D(0) or not wp.isfinite(beta) or wp.abs(beta) >= D(1):
                invalid = 1
            winding += beta
            data.vertex[start + i] = w[i]
            data.beta[start + i] = beta if boundary == 0 else -beta
        if wp.abs(wp.tile_sum(wp.tile(winding))[0] + D(2)) > D(1e-9):
            invalid = 1
    if wp.tile_max(wp.tile(invalid))[0] != 0:
        return False

    # For disjoint simple contours one point determines containment.
    if lane == 0 and not inside(work.inner[0], work.outer, data.beta, EPS):
        invalid = 1
    for i in range(lane, size, wp.block_dim()):
        k = _next(i, data.m, size)
        for j in range(i + 1, size):
            end = _next(j, data.m, size)
            if j != k and end != i and _intersect(data.vertex[i], data.vertex[k], data.vertex[j], data.vertex[end]):
                invalid = 1
    if wp.tile_max(wp.tile(invalid))[0] != 0:
        return False

    q = data.qdata
    for j in range(lane, size + 1, wp.block_dim()):
        jacobi_column(j, D(0), data.beta, D(0), q, work.off_diagonal)
        for row in range(q.shape[0]):
            col = j + size + 1
            if j < size:
                q[row, col] *= wp.pow(D(1) + q[row, j], -data.beta[j])
            if not wp.isfinite(q[row, j]) or not wp.isfinite(q[row, col]):
                invalid = 1
    return wp.tile_max(wp.tile(invalid))[0] == 0


@wp.func
def _spacing(data: AnnulusData):
    least = D(wp.inf)
    size = data.vertex.shape[0]
    for i in range(size):
        gap = wp.length(data.prevertex[i] - data.prevertex[_next(i, data.m, size)])
        if not wp.isfinite(gap):
            return D(0)
        least = wp.min(least, gap)
    return least


@wp.func
def _column(work: AnnulusWork, j: int):
    # Immutable geometry and quadrature rules are common to every column.
    data = AnnulusData()
    data.m = work.data.m
    data.vertex = work.data.vertex
    data.beta = work.data.beta
    data.qdata = work.data.qdata
    data.prevertex = work.prevertex[j]
    data.phi = work.phi[j]
    data.theta = work.theta[j]
    data.powers = work.powers[j]
    return data


@wp.func
def _step(x: D):
    return D(1.4901161193847656e-8) * wp.max(D(1), wp.abs(x))


@wp.func
def _direction(work: AnnulusWork, lane: int):
    n = work.x.shape[0]
    gap = D(wp.inf)
    for j in range(lane, n, wp.block_dim()):
        data = _column(work, j)
        for i in range(n):
            work.trial[j, i] = work.x[i]
        work.trial[j, j] += _step(work.x[j])
        work.delta[j] = -work.residual[j]
        _transform(data, work.trial[j])
        gap = wp.min(gap, _spacing(data))
    if wp.tile_min(wp.tile(gap))[0] <= _MIN_GAP:
        return _CROWDED, D(0)

    # Evaluate (side or bridge, finite difference column) pairs independently.
    # Each complex residual supplies two distinct rows of the real Jacobian.
    failed = wp.int32(0)
    rows = n - 3
    for task in range(lane, rows * n, wp.block_dim()):
        j = task % n
        i, pair, value = _residual_component(_column(work, j), task // n)
        h = _step(work.x[j])
        work.jacobian[i, j] = (value[0] - work.residual[i]) / h
        if pair:
            work.jacobian[i + 1, j] = (value[1] - work.residual[i + 1]) / h
        if not wp.isfinite(value):
            failed = 1
    if wp.tile_max(wp.tile(failed))[0] != 0:
        return _NUMERICAL, D(0)
    scale = D(0)
    if lane == 0:  # noqa: SIM102 - Only one lane may modify the system in place.
        if linear_solve(work.jacobian, work.delta):
            scale = D(1)
            for i in range(n):
                if not wp.isfinite(work.delta[i]):
                    scale = D(0)
                elif wp.abs(work.delta[i]) * scale > D(8):
                    scale = D(8) / wp.abs(work.delta[i])
    alpha = wp.tile_sum(wp.tile(scale))[0]
    if alpha == D(0):
        return _NUMERICAL, alpha
    return _SOLVED, alpha


@wp.func
def _evaluate(work: AnnulusWork, lane: int, alpha: D):
    gap = D(wp.inf)
    if lane == 0:
        if alpha == D(0):
            work.x[1] = D(0)
            work.x[2] = D(0)
            _seed(work.data, work.x)
            _transform(work.data, work.x)
        else:
            for i in range(work.x.shape[0]):
                work.trial[0, i] = work.x[i] + alpha * work.delta[i]
            _transform(work.data, work.trial[0])
        gap = _spacing(work.data)
    least = wp.tile_min(wp.tile(gap))[0]
    if least <= _MIN_GAP:
        return D(wp.inf), least
    cost = D(0)
    for task in range(lane, work.data.vertex.shape[0] - 1, wp.block_dim()):
        i, pair, value = _residual_component(work.data, task)
        work.residual[i] = value[0]
        if pair:
            work.residual[i + 1] = value[1]
        cost += wp.length_sq(value)
    return wp.sqrt(wp.tile_sum(wp.tile(cost))[0]), least


@wp.func
def _newton(work: AnnulusWork, lane: int, tol: D, maxiter: int):
    if not wp.isfinite(tol) or tol <= D(0) or maxiter < 1 or not _initialize(work, lane):
        return _INVALID, 0, D(wp.inf), D(0)
    norm, gap = _evaluate(work, lane, D(0))
    for iteration in range(maxiter):
        if norm <= tol:
            return _SOLVED, iteration, norm, gap
        if not wp.isfinite(norm):
            return _NUMERICAL, iteration, norm, gap
        code, alpha = _direction(work, lane)
        if code != _SOLVED:
            return code, iteration, norm, gap
        accepted = wp.bool(False)
        for backtrack in range(32):
            trial_norm, trial_gap = _evaluate(work, lane, alpha)
            if trial_norm < norm:
                norm = trial_norm
                gap = trial_gap
                accepted = True
                break
            alpha *= D(0.5)
        if not accepted:
            return _STALLED, iteration, norm, gap
        # Publish the accepted parameters before building the next Jacobian.
        bad = wp.int32(0)
        for i in range(lane, work.x.shape[0], wp.block_dim()):
            work.x[i] = work.trial[0, i]
            if not wp.isfinite(work.x[i]):
                bad = 1
        if wp.tile_max(wp.tile(bad))[0] != 0:
            return _NUMERICAL, iteration, norm, gap
    if norm <= tol:
        return _SOLVED, maxiter, norm, gap
    return _LIMIT, maxiter, norm, gap


@wp.func
def tile_solve_annulus(work: AnnulusWork, lane: int, tol: D, maxiter: int):
    """Solve one annulus in a tile and return the same success flag to every lane.

    Pass the last index from wp.tid() as lane. All lanes must participate.
    Use work.data for queries only on success.
    """
    code, steps, norm, gap = _newton(work, lane, tol, maxiter)
    if lane == 0:
        result = AnnulusDiagnostics()
        result.code = code
        result.iterations = steps
        result.error = norm
        result.min_gap = gap
        work.diagnostics[work.index] = result
        if code != _SOLVED:
            theta = _Theta()
            theta.u = D(wp.nan)
            theta.c = C(D(wp.nan), D(wp.nan))
            work.data.theta[0] = theta
    return wp.tile_max(wp.tile(code))[0] == _SOLVED


@wp.kernel(enable_backward=False)
def _solve_kernel(works: wp.array[AnnulusWork], tol: D, maxiter: int, status: wp.array[bool]):
    instance, lane = wp.tid()
    success = tile_solve_annulus(works[instance], lane, tol, maxiter)
    if lane == 0:
        status[instance] = success


class AnnulusBatch:
    """Allocate maps for pairs of bounded counterclockwise polygons.

    Supply a sequence of (outer, inner) pairs of flat Warp vec2d arrays on
    one device. The hole must be strictly inside its outer boundary. Keep
    this object alive while kernels use its work array or captured graph.
    """

    def __init__(self, boundaries, order=8):
        if not boundaries or order < 4:
            raise ValueError("Provide at least one boundary pair and a quadrature order >= 4")
        device = boundaries[0][0].device
        self.device = device
        self.diagnostics = wp.zeros(len(boundaries), dtype=AnnulusDiagnostics, device=device)
        self.status = wp.zeros(len(boundaries), dtype=bool, device=device)
        self.maps = []
        self._storage = []
        for index, (outer, inner) in enumerate(boundaries):
            for polygon in (outer, inner):
                if polygon.dtype != C or polygon.ndim != 1:
                    raise TypeError("Expected flat Warp vec2d arrays")
                if polygon.size < 3 or polygon.device != device:
                    raise ValueError("Each polygon needs at least three vertices on the same device")
            count = outer.size + inner.size
            n = count + 2
            data = AnnulusData()
            data.m = outer.size
            data.vertex = wp.empty(count, dtype=C, device=device)
            data.beta = wp.empty(count, dtype=D, device=device)
            data.qdata = wp.empty((order, 2 * (count + 1)), dtype=D, device=device)
            data.prevertex = wp.empty(count, dtype=C, device=device)
            data.phi = wp.empty(count, dtype=D, device=device)
            data.theta = wp.empty(1, dtype=_Theta, device=device)
            data.powers = wp.empty(8, dtype=D, device=device)
            work = AnnulusWork()
            work.outer = outer
            work.inner = inner
            work.data = data
            work.off_diagonal = wp.empty((order, count + 1), dtype=D, device=device)
            work.x = wp.empty(n, dtype=D, device=device)
            work.residual = wp.empty(n, dtype=D, device=device)
            work.delta = wp.empty(n, dtype=D, device=device)
            work.jacobian = wp.empty((n, n), dtype=D, device=device)
            work.trial = wp.empty((n, n), dtype=D, device=device)
            work.prevertex = wp.empty((n, count), dtype=C, device=device)
            work.phi = wp.empty((n, count), dtype=D, device=device)
            work.theta = wp.empty((n, 1), dtype=_Theta, device=device)
            work.powers = wp.empty((n, 8), dtype=D, device=device)
            work.diagnostics = self.diagnostics
            work.index = index
            self.maps.append(data)
            self._storage.append(work)
        self.work = wp.array(self._storage, dtype=AnnulusWork, device=device)

    def solve(self, tol=1e-10, maxiter=50, block_dim=32):
        """Recompute all maps and return one device boolean per boundary pair."""
        if not math.isfinite(tol) or tol <= 0 or maxiter < 1:
            raise ValueError("Require finite positive tolerance and a positive iteration count")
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
