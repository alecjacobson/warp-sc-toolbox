"""Cooperative parameter iteration for rectangle maps with single-edge ends."""

import warp as wp

from .batch import _rules, _tile_initialize
from .core import EPS, PI, C, D, cexp, div, mul
from .elliptic import ellipkkp
from .strip import StripData, _boundary_log_magnitude, _rect_prevertex, _stquad_rows, _strip_log_factor
from .strip_batch import (
    _CROWDED,
    _INVALID,
    _NOT_CONVERGED,
    _NUMERICAL,
    _SOLVED,
    StripDiagnostics,
    StripWork,
    _prepare_kernel,
)


@wp.func
def _place(work: StripWork, width: D):
    # Set x(A)=x(D)=0, x(B)=x(C)=L and preserve the relative gaps on
    # each chain. The first pass measures lengths in physical units.
    # Subsequent passes already have gaps in units of the strip height.
    s = work.data
    b = s.indices[1]
    d = s.indices[3]
    gap = work.disk.gap
    lower = D(0)
    upper = D(0)
    for i in range(b):
        lower += gap[i]
    for i in range(b + 1, d):
        upper += gap[i]
    length = (lower + upper) * D(0.5) / width
    if not wp.isfinite(length) or wp.min(lower, upper) <= D(0):
        return False
    x = D(0)
    for i in range(b):
        s.z[i] = C(x, D(0))
        gap[i] = gap[i] * length / lower
        x += gap[i]
    s.z[b] = C(length, D(0))
    x = D(0)
    for k in range(d - b - 1):
        i = d - k - 1
        s.z[i + 1] = C(x, D(1))
        gap[i] = gap[i] * length / upper
        x += gap[i]
    s.z[b + 1] = C(length, D(1))
    return True


@wp.kernel(enable_backward=False)
def _start_kernel(works: wp.array[StripWork], status: wp.array[bool]):
    instance, lane = wp.tid()
    work = works[instance]
    valid = _tile_initialize(work.disk, lane)
    if lane == 0:
        s = work.data
        if valid:
            width = D(0.5) * (work.disk.gap[s.indices[1]] + work.disk.gap[s.indices[3]])
            valid = _place(work, width)
        work.disk.active[0] = int(valid)
        status[instance] = False
        s.constant[0] = C(D(wp.nan))
        s.periods[0] = wp.vec3d(D(wp.nan))
        report = StripDiagnostics()
        report.code = wp.where(valid, _NOT_CONVERGED, _INVALID)
        report.error = D(wp.inf)
        report.iterations = 0
        report.min_gap = D(0)
        work.diagnostics[instance] = report


@wp.func
def _horizontal_factor(delta: C, upper: bool):
    # Same-side factors are imaginary, opposite-side factors positive real.
    t = delta[0] * (D(0.5) * PI)
    angle = D(0)
    same_side = delta[1] == D(0)
    if same_side:
        angle = wp.sign(t) * wp.where(upper, D(0.5) * PI, D(-0.5) * PI)
    return C(_boundary_log_magnitude(wp.abs(t), same_side), angle)


@wp.func
def _panel(s: StripData, start: C, end: C, index: int, horizontal: bool, lane: int):
    # Apply the same distance and horizontal ellipse limits as stquad,
    # sharing the nearest-source search across all quadrature nodes.
    limit = D(wp.inf)
    direction = wp.sign(end[0] - start[0])
    factor = wp.where(index >= 0, D(1.75), D(2))
    for k in range(lane, s.z.shape[0], wp.block_dim()):
        delta = s.z[k] - start
        if k != index:
            limit = wp.min(limit, factor * wp.length(delta))
        dx = delta[0] * direction
        if horizontal and dx > D(0):
            scale = D(0.4375)
            bound = wp.abs(delta[1]) / D(0.75)
            if dx > bound:
                bound = (dx - wp.sqrt(D(0.5625) * dx * dx - scale * delta[1] * delta[1])) / scale
            limit = wp.min(limit, bound)
    step = wp.tile_min(wp.tile(limit))[0]
    if step < wp.length(end - start):
        return start + (end - start) * (step / wp.length(end - start))
    return end


@wp.func
def _integral(s: StripData, anchor: int, end: C, horizontal: bool, lane: int):
    # Eight adjacent lanes share a quadrature node. Tile reductions are
    # uniform across the block even when the rule has fewer than 16 rows.
    n = s.z.shape[0]
    index = anchor
    start = s.z[anchor]
    total = C()
    for _ in range(256):
        if start == end:
            return total
        target = _panel(s, start, end, index, horizontal, lane)
        if target == start or not wp.isfinite(target):
            break
        half = (target - start) * D(0.5)
        column = wp.where(index >= 0, index, n)
        scale = D(1)
        if index >= 0:
            scale = wp.pow(wp.length(half), s.beta[index])
        for base in range(0, s.qdat.shape[0], wp.block_dim() // 8):
            q = base + lane // 8
            exponent = C()
            if q < s.qdat.shape[0]:
                offset = half * (D(1) + s.qdat[q, column])
                for k in range(lane % 8, n, 8):
                    beta = s.beta[k]
                    if beta != D(0):
                        delta = (start - s.z[k]) + offset
                        upper = s.z[k][1] != D(0)
                        term = C()
                        if horizontal:
                            term = _horizontal_factor(delta, upper)
                        else:
                            term = _strip_log_factor(delta, upper)
                        if k == index:
                            term[0] -= wp.log(wp.length(delta))
                        exponent += beta * term
            real = wp.tile(exponent[0])
            imag = wp.tile(exponent[1])
            value = C()
            first = lane - lane % 8
            for k in range(8):
                value += C(real[first + k], imag[first + k])
            if lane % 8 == 0 and q < s.qdat.shape[0]:
                weight = half * (scale * s.qdat[q, column + n + 1])
                total += mul(weight, cexp(value))
        start = target
        index = -1
    return C(D(wp.nan))


@wp.kernel(enable_backward=False)
def _integrate_kernel(works: wp.array[StripWork]):
    instance, i, side, lane = wp.tid()
    work = works[instance]
    s = work.data
    n = s.w.shape[0]
    if work.disk.active[0] == 0 or i >= n:
        return
    j = (i + 1) % n
    horizontal = s.z[i][1] == s.z[j][1]
    mid = (s.z[i] + s.z[j]) * D(0.5)
    anchor = wp.where(side == 0, i, j)
    integral = C()
    if wp.block_dim() == 1:
        integral = _stquad_rows(s, s.z[anchor], mid, anchor, horizontal, 0, 1)
    else:
        partial = _integral(s, anchor, mid, horizontal, lane)
        integral = C(wp.tile_sum(wp.tile(partial[0]))[0], wp.tile_sum(wp.tile(partial[1]))[0])
    if lane == 0:
        # Neither set of prevertices is in use before convergence.
        if side == 0:
            work.disk.data.z[i] = integral
        else:
            s.rect_z[i] = integral


@wp.func
def _finish_channel(s: StripData, lane: int):
    length = s.z[s.indices[1]][0]
    k, kp = ellipkkp(length)
    # The elliptic conversion divides by squared distances proportional
    # to exp(-2*pi*L) at the far end. Reject an unrepresentable map.
    if not wp.isfinite(k + kp) or not wp.isfinite(wp.exp(D(2) * PI * length)):
        return _NUMERICAL, D(0)
    n = s.w.shape[0]
    smallest = D(wp.inf)
    bad = wp.int32(0)
    for i in range(lane, n, wp.block_dim()):
        r = _rect_prevertex(s.z[i], length, k, kp)
        s.rect_z[i] = r
        if not wp.isfinite(r):
            bad = 1
        smallest = wp.min(smallest, wp.length(s.z[(i + 1) % n] - s.z[i]))
    if wp.tile_max(wp.tile(bad))[0] != 0:
        return _NUMERICAL, D(0)
    spacing = D(wp.inf)
    for i in range(lane, n, wp.block_dim()):
        edge = s.rect_z[(i + 1) % n] - s.rect_z[i]
        gap = edge[1]
        if i == s.indices[1]:
            gap = -edge[0]
        elif i == n - 1:
            gap = edge[0]
        elif i > s.indices[1]:
            gap = -edge[1]
        spacing = wp.min(spacing, gap)
    min_gap = wp.tile_min(wp.tile(spacing))[0]
    strip_gap = wp.tile_min(wp.tile(smallest))[0]
    if min_gap <= wp.max(D(16) * EPS * wp.max(D(1), k + kp), D(2) * s.tol) or strip_gap <= D(2) * s.tol:
        return _CROWDED, min_gap
    if lane == 0:
        s.periods[0] = wp.vec3d(length, k, kp)
    return _SOLVED, min_gap


@wp.kernel(enable_backward=False)
def _advance_kernel(works: wp.array[StripWork], status: wp.array[bool], tol: D, iteration: int, limit: int):
    instance, lane = wp.tid()
    work = works[instance]
    if work.disk.active[0] == 0:
        return
    s = work.data
    n = s.w.shape[0]
    b = s.indices[1]
    # The end integrals fix both scale and rotation. Compare all edges,
    # including both ends, against the same multiplier before accepting.
    edges = work.disk.data.z
    right = div(s.w[b + 1] - s.w[b], edges[b] - s.rect_z[b])
    left = div(s.w[0] - s.w[n - 1], edges[n - 1] - s.rect_z[n - 1])
    scale = (right + left) * D(0.5)
    local_error = D(0)
    for i in range(lane, n, wp.block_dim()):
        ratio = div(s.w[(i + 1) % n] - s.w[i], mul(scale, edges[i] - s.rect_z[i]))
        if not wp.isfinite(ratio) or ratio == C():
            local_error = D(wp.inf)
        else:
            local_error = wp.max(local_error, wp.length(ratio - C(D(1), D(0))))
            if i != b and i != n - 1:
                work.disk.gap[i] = work.disk.gap[i] * wp.length(ratio)
    error = wp.tile_max(wp.tile(local_error))[0]
    code = _NOT_CONVERGED
    spacing = D(0)
    if not wp.isfinite(error):
        code = _NUMERICAL
    elif error <= tol:
        code, spacing = _finish_channel(s, lane)
    if lane == 0:
        active = code == _NOT_CONVERGED and iteration < limit
        if active and not _place(work, D(1)):
            code = _NUMERICAL
            active = False
        if code == _SOLVED:
            s.constant[0] = scale
        work.disk.active[0] = int(active)
        status[instance] = code == _SOLVED
        report = StripDiagnostics()
        report.code = code
        report.iterations = iteration
        report.error = error
        report.min_gap = spacing
        work.diagnostics[instance] = report


def solve_channel(batch, tol, maxiter):
    """Queue a fixed launch schedule with device-side convergence checks."""
    count = len(batch.maps)
    n = batch._disk._max_vertices
    args = {"dim": count, "block_dim": 128, "device": batch.device}
    wp.launch_tiled(_prepare_kernel, inputs=[batch.work], **args)
    wp.launch_tiled(_start_kernel, inputs=[batch.work, batch.status], **args)
    wp.launch(_rules, (count, n + 1), inputs=[batch._disk.work], device=batch.device)
    for iteration in range(1, maxiter + 1):
        wp.launch_tiled(_integrate_kernel, dim=(count, n, 2), inputs=[batch.work], block_dim=128, device=batch.device)
        wp.launch_tiled(_advance_kernel, inputs=[batch.work, batch.status, tol, iteration, maxiter], **args)
    return batch.status
