"""Implicit derivatives of small disk, half-plane and exterior maps.

Differentiate the solved constraints F(y, w) = 0 at fixed normalization.
Centered differences approximate derivatives of F and of the forward
integral. The nonlinear solver and its stopping decisions are never traced.
"""

import math

import numpy as np
import warp as wp

from .canonical import (
    EXTERIOR,
    HALF_PLANE,
    DiskMap,
    ExterMap,
    HplMap,
    MapData,
    _arc_midpoint,
    _edge_integral,
    _nearest,
    _prevertices,
    _residual,
    derivative,
    forward_raw,
    inverse_map,
    quadrature,
)
from .core import EPS, C, D, as_complex, div, jacobi_column, mul, to_numpy, turning_angle


@wp.struct
class MapVariationData:
    """Hold the base map and two linearized perturbations for use in caller kernels."""

    base: MapData
    plus: MapData
    minus: MapData
    step: wp.array[D]
    dy: wp.array[D]
    status: wp.array[int]


@wp.kernel(enable_backward=False)
def _jacobian_kernel(
    base: MapData,
    y: wp.array[D],
    relative: D,
    parameters: wp.array2d[D],
    prevertices: wp.array2d[C],
    values: wp.array2d[D],
    jac: wp.array2d[D],
):
    # Each column owns its parameter and prevertex buffers. Reuse the
    # original residual without mutating the map shared by all queries.
    j = wp.tid()
    local = MapData()
    local.kind = base.kind
    local.w = base.w
    local.z = prevertices[j]
    local.beta = base.beta
    local.q = base.q
    for i in range(y.shape[0]):
        parameters[j, i] = y[i]
    step = relative * wp.max(D(1), wp.abs(y[j]))
    for side in range(2):
        parameters[j, j] = y[j] + (D(1) - D(2) * D(side)) * step
        _residual(local, parameters[j], values[j])
        for row in range(y.shape[0]):
            if side == 0:
                jac[row, j] = values[j, row]
            else:
                jac[row, j] = (jac[row, j] - values[j, row]) / (D(2) * step)


@wp.kernel(enable_backward=False)
def _factor_kernel(base: MapData, lu: wp.array2d[D], pivots: wp.array[int], status: wp.array[int]):
    status[0] = 0
    for i in range(base.w.shape[0]):
        angle = turning_angle(base.w, i)
        if (
            not wp.isfinite(angle)
            or wp.abs(angle) >= D(1)
            or wp.abs(angle - base.beta[i]) > D(128) * EPS
            or wp.abs(angle) < D(128) * EPS
        ):
            status[0] = 1
            return
    # Cache a pivoted LU factorization. Repeated directions then require
    # just two triangular substitutions, including for non-symmetric F_y.
    n = pivots.shape[0]
    scale = D(0)
    for i in range(n):
        for j in range(n):
            if not wp.isfinite(lu[i, j]):
                status[0] = 2
                return
            scale = wp.max(scale, wp.abs(lu[i, j]))
    for k in range(n):
        pivot = int(k)
        for i in range(k + 1, n):
            if wp.abs(lu[i, k]) > wp.abs(lu[pivot, k]):
                pivot = i
        if wp.abs(lu[pivot, k]) <= D(n) * EPS * scale:
            status[0] = 2
            return
        pivots[k] = pivot
        if pivot != k:
            for j in range(n):
                saved = lu[k, j]
                lu[k, j] = lu[pivot, j]
                lu[pivot, j] = saved
        for i in range(k + 1, n):
            lu[i, k] = lu[i, k] / lu[k, k]
            for j in range(k + 1, n):
                lu[i, j] -= lu[i, k] * lu[k, j]


@wp.func
def _vertex_index(m: MapData, i: int):
    # ExterMap traverses the polygon clockwise in its internal arrays.
    if m.kind == EXTERIOR:
        return m.w.shape[0] - 1 - i
    return i


@wp.func
def _shortest_edge(m: MapData):
    length = D(wp.inf)
    n = m.w.shape[0]
    for i in range(n):
        length = wp.min(length, wp.length(m.w[(i + 1) % n] - m.w[i]))
    return length


@wp.func
def _update_angles(base: MapData, m: MapData):
    for i in range(m.w.shape[0]):
        angle = turning_angle(m.w, i)
        if not wp.isfinite(angle) or wp.abs(angle) >= D(1) or wp.abs(angle - base.beta[i]) > D(1):
            return False
        # The half-plane factor at infinity has no quadrature column.
        if i < m.beta.shape[0]:
            m.beta[i] = angle
    return True


@wp.kernel(enable_backward=False)
def _perturb_kernel(v: MapVariationData, direction: wp.array[C], relative: D):
    norm = D(0)
    n = direction.shape[0]
    v.status[0] = 0
    for i in range(n):
        if not wp.isfinite(direction[i]):
            v.status[0] = 3
            return
        norm = wp.max(norm, wp.length(direction[i]))
    step = D(1)
    if norm > D(0):
        step = relative * _shortest_edge(v.base) / norm
    if step <= D(0) or not wp.isfinite(step):
        v.status[0] = 3
        return
    v.step[0] = step
    for i in range(n):
        delta = direction[_vertex_index(v.base, i)] * step
        v.plus.w[i] = v.base.w[i] + delta
        v.minus.w[i] = v.base.w[i] - delta
    if not _update_angles(v.base, v.plus) or not _update_angles(v.base, v.minus):
        v.status[0] = 3


@wp.kernel(enable_backward=False)
def _rules_kernel(v: MapVariationData, work: wp.array2d[D]):
    if v.status[0] == 0:
        i = wp.tid()
        jacobi_column(i, D(0), v.plus.beta, D(0), v.plus.q, work)
        jacobi_column(i, D(0), v.minus.beta, D(0), v.minus.q, work)


@wp.func
def _finish_direction(m: MapData, y: wp.array[D]):
    _prevertices(m, y)
    midpoint = (m.z[0] + m.z[1]) * D(0.5)
    if m.kind == EXTERIOR:
        midpoint = _arc_midpoint(m.z[0], m.z[1])
    m.c[0] = div(m.w[1] - m.w[0], _edge_integral(m, 0, 1, midpoint))
    return wp.isfinite(m.c[0]) and wp.length_sq(m.c[0]) > D(0)


@wp.func
def _invalidate_direction(v: MapVariationData, code: int):
    v.status[0] = code
    for i in range(v.dy.shape[0]):
        v.dy[i] = D(wp.nan)


@wp.kernel(enable_backward=False)
def _implicit_kernel(
    v: MapVariationData,
    y: wp.array[D],
    lu: wp.array2d[D],
    pivots: wp.array[int],
    positive: wp.array[D],
    negative: wp.array[D],
):
    if v.status[0] != 0:
        _invalidate_direction(v, v.status[0])
        return
    # F_w dw perturbs both the side lengths and the quadrature exponents,
    # while y stays fixed. Solve F_y dy = -F_w dw.
    n = y.shape[0]
    h = v.step[0]
    if n > 0:
        _residual(v.plus, y, positive)
        _residual(v.minus, y, negative)
        for i in range(n):
            v.dy[i] = (negative[i] - positive[i]) / (D(2) * h)
        for i in range(n):
            pivot = pivots[i]
            saved = v.dy[i]
            v.dy[i] = v.dy[pivot]
            v.dy[pivot] = saved
        for i in range(n):
            for j in range(i):
                v.dy[i] -= lu[i, j] * v.dy[j]
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, n):
                v.dy[i] -= lu[i, j] * v.dy[j]
            v.dy[i] = v.dy[i] / lu[i, i]
            if not wp.isfinite(v.dy[i]):
                _invalidate_direction(v, 4)
                return
            positive[i] = y[i] + h * v.dy[i]
            negative[i] = y[i] - h * v.dy[i]
    if not _finish_direction(v.plus, positive) or not _finish_direction(v.minus, negative):
        _invalidate_direction(v, 4)


@wp.func
def _interior(m: MapData, point: C):
    if not wp.isfinite(point):
        return False
    if m.kind == HALF_PLANE:
        return point[1] > D(0)
    if m.kind == EXTERIOR and wp.length(point) < m.tol:
        return False
    return wp.length_sq(point) < D(1)


@wp.func(inline=False)
def map_shape_jvp(v: MapVariationData, point: C):
    """Return the change in the image of a fixed interior canonical point, or NaN on failure."""
    if v.status[0] != 0 or not _interior(v.base, point):
        return C(D(wp.nan))
    if v.base.kind == EXTERIOR:
        # The exterior map subdivides the integration path near its pole.
        return (forward_raw(v.plus, point) - forward_raw(v.minus, point)) / (D(2) * v.step[0])
    # Use the same integration anchor on each side of a Voronoi boundary.
    j = _nearest(v.base.z, point)
    plus = v.plus.w[j] + mul(v.plus.c[0], quadrature(v.plus, v.plus.z[j], point, j))
    minus = v.minus.w[j] + mul(v.minus.c[0], quadrature(v.minus, v.minus.z[j], point, j))
    return (plus - minus) / (D(2) * v.step[0])


@wp.func(inline=False)
def map_inverse_shape_jvp(v: MapVariationData, point: C):
    """Return the inverse shape derivative at a fixed polygon point and a validity flag."""
    if v.status[0] != 0:
        return C(D(wp.nan)), False
    z, ok = inverse_map(v.base, point)
    if not ok or not _interior(v.base, z):
        return C(D(wp.nan)), False
    # Differentiate f(z(w),w) = point with the right side held fixed.
    result = -div(map_shape_jvp(v, z), derivative(v.base, z))
    if not wp.isfinite(result):
        return C(D(wp.nan)), False
    return result, True


@wp.kernel(enable_backward=False)
def _shape_kernel(v: MapVariationData, points: wp.array[C], inverse: bool, out: wp.array[C]):
    i = wp.tid()
    if inverse:
        value, _ok = map_inverse_shape_jvp(v, points[i])
        out[i] = value
    else:
        out[i] = map_shape_jvp(v, points[i])


def _perturbed_map(base):
    result = MapData()
    result.kind = base.kind
    result.tol = base.tol
    result.w = wp.empty_like(base.w)
    result.z = wp.empty_like(base.z)
    result.c = wp.empty_like(base.c)
    result.beta = wp.empty(base.q.shape[1] // 2 - 1, dtype=D, device=base.w.device)
    result.q = wp.empty_like(base.q)
    result.base = base.base
    result.image = base.image
    return result


class MapVariation:
    """Store the derivative for one direction in vertex space, reusable across queries."""

    def __init__(self, factor, dw):
        self._factor = factor
        m = factor.mapping
        device = m.device
        v = MapVariationData()
        v.base = m.data
        v.plus = _perturbed_map(m.data)
        v.minus = _perturbed_map(m.data)
        v.dy = wp.empty_like(m._parameters)
        v.step = wp.empty(1, dtype=D, device=device)
        v.status = wp.empty(1, dtype=int, device=device)
        self._work = wp.empty((v.base.q.shape[0], v.base.q.shape[1] // 2), dtype=D, device=device)
        self._positive = wp.empty_like(v.dy)
        self._negative = wp.empty_like(v.dy)
        self.data = v
        self.update(dw)
        code = int(v.status.numpy()[0])
        if code == 3:
            raise ValueError("Direction or perturbed polygon is nonfinite or degenerate")
        if code:
            raise ArithmeticError("Shape derivative failed to produce finite parameters")

    def update(self, dw):
        """Replace the direction in place on device, reusing all buffers during graph capture.

        Pass one vec2d per normalized vertex on the original device. This
        operation is asynchronous. A nonzero data.status[0] invalidates the
        direction and all subsequent queries return NaN until a valid update.
        Keep this variation and dw alive when replaying a graph.
        """
        factor = self._factor
        m = factor.mapping
        device = m.device
        if not isinstance(dw, wp.array) or dw.dtype != C or dw.shape != m.data.w.shape or dw.device != device:
            raise ValueError("Expected one vec2d direction per normalized vertex on the map device")
        v = self.data
        wp.launch(_perturb_kernel, 1, inputs=[v, dw, factor.step], device=device)
        wp.launch(_rules_kernel, self._work.shape[1], inputs=[v, self._work], device=device)
        wp.launch(
            _implicit_kernel,
            1,
            inputs=[v, m._parameters, factor._lu, factor._pivots, self._positive, self._negative],
            device=device,
        )

    def _query(self, points, inverse):
        p = as_complex(points, self.data.base.w.device)
        out = wp.empty_like(p)
        if p.size:
            wp.launch(_shape_kernel, p.size, inputs=[self.data, p, inverse, out], device=p.device)
        return to_numpy(out).reshape(np.shape(points))

    def eval(self, zp):
        """Return the change of polygon images at fixed canonical points."""
        return self._query(zp, False)

    def evalinv(self, wp):
        """Return the change of canonical preimages at fixed polygon points."""
        return self._query(wp, True)


class MapSensitivity:
    """Factor the parameter Jacobian of a direct canonical map for repeated shape derivatives.

    The vertex order is that of mapping.polygon. Angles must follow the
    geometry. Perturbations must preserve the ordering and normalization.
    The dense factorization targets small polygons. The first-order JVP and
    VJP are independent of Tape and do not support higher-order derivatives.

    Args:
        mapping: Solved DiskMap, HplMap or ExterMap for a finite polygon.
            Do not modify its state during use.
        step: Relative difference step in normalized parameter space and
            as a fraction of the shortest polygon edge in vertex space.
    """

    def __init__(self, mapping, step=1e-5):
        if not isinstance(mapping, (DiskMap, HplMap, ExterMap)):
            raise TypeError("MapSensitivity requires a direct DiskMap, HplMap or ExterMap")
        if mapping.polygon.is_inf:
            raise ValueError("MapSensitivity requires a bounded polygon")
        if not math.isfinite(step) or not 0 < step < 0.5:
            raise ValueError("Relative step must lie between zero and one half")
        self.mapping = mapping
        self.step = float(step)
        self._vertex_partials = None
        y = mapping._parameters
        device = y.device
        n = y.size
        self._lu = wp.empty((n, n), dtype=D, device=device)
        self._pivots = wp.empty(n, dtype=int, device=device)
        if n:
            parameters = wp.empty_like(self._lu)
            z = wp.empty((n, mapping.data.w.size), dtype=C, device=device)
            values = wp.empty_like(self._lu)
            wp.launch(
                _jacobian_kernel, n, inputs=[mapping.data, y, self.step, parameters, z, values, self._lu], device=device
            )
        status = wp.empty(1, dtype=int, device=device)
        wp.launch(_factor_kernel, 1, inputs=[mapping.data, self._lu, self._pivots, status], device=device)
        code = int(status.numpy()[0])
        if code == 1:
            raise ValueError("MapSensitivity requires geometric angles without flat vertices or slits")
        if code:
            raise ArithmeticError("The parameter Jacobian is singular or nonfinite")

    @property
    def parameters(self):
        """Return the solved real log-gap parameters as a read-only-by-contract device array."""
        return self.mapping._parameters

    def direction(self, dw):
        """Prepare a direction from complex NumPy values or a flat vec2d Warp array.

        Supply one vertex velocity per vertex of mapping.polygon. Each returned
        MapVariation owns its perturbation buffers and leaves the original map
        unchanged. Preparation reads a single status flag from the device.
        """
        if not isinstance(dw, wp.array):
            dw = as_complex(dw, self.mapping.device)
        return MapVariation(self, dw)

    def parameter_vjp(self, seed):
        """Pull a real parameter cotangent back to the polygon vertices.

        Supply a flat real NumPy array or a float64 Warp array matching
        parameters. The first call caches the vertex partials. Each returned
        ParameterAdjoint owns its output and scratch buffers. Construction
        reads a status flag from the device. Use update for graph capture.
        """
        if not isinstance(seed, wp.array):
            if np.iscomplexobj(seed):
                raise TypeError("Parameter cotangents must be real")
            values = np.asarray(seed, dtype=float)
            if values.shape != self.parameters.shape:
                raise ValueError("Expected a flat vector of one cotangent per parameter")
            seed = wp.array(values, dtype=D, device=self.mapping.device)
        return ParameterAdjoint(self, seed)


class DiskSensitivity(MapSensitivity):
    """Factor the Jacobian for a bounded DiskMap with geometric angles."""

    def __init__(self, mapping, step=1e-5):
        if not isinstance(mapping, DiskMap):
            raise TypeError("DiskSensitivity requires a direct DiskMap")
        super().__init__(mapping, step)


# Preserve the original disk-only API for existing user kernels.
DiskVariation = MapVariation
DiskVariationData = MapVariationData
disk_shape_jvp = map_shape_jvp
disk_inverse_shape_jvp = map_inverse_shape_jvp


@wp.struct
class _VertexWorkspace:
    w: wp.array2d[C]
    z: wp.array2d[C]
    beta: wp.array2d[D]
    q: wp.array3d[D]
    off_diagonal: wp.array3d[D]
    residual: wp.array2d[D]


@wp.kernel(enable_backward=False)
def _vertex_partials_kernel(
    base: MapData,
    y: wp.array[D],
    relative: D,
    work: _VertexWorkspace,
    partials: wp.array2d[D],
    valid: wp.array[bool],
):
    # One thread owns each real coordinate. Keep y fixed while rebuilding
    # the geometry-dependent quadrature weights on either side of w.
    axis = wp.tid()
    valid[axis] = False
    local = MapData()
    local.kind = base.kind
    local.w = work.w[axis]
    local.z = work.z[axis]
    local.beta = work.beta[axis]
    local.q = work.q[axis]
    index = _vertex_index(base, axis // 2)
    h = relative * _shortest_edge(base)
    if not wp.isfinite(h) or h <= D(0):
        return
    delta = C()
    delta[axis % 2] = h
    for i in range(base.w.shape[0]):
        local.w[i] = base.w[i]
    for side in range(2):
        local.w[index] = base.w[index] + (D(1) - D(2) * D(side)) * delta
        if not _update_angles(base, local):
            return
        for i in range(local.q.shape[1] // 2):
            jacobi_column(i, D(0), local.beta, D(0), local.q, work.off_diagonal[axis])
        _residual(local, y, work.residual[axis])
        for j in range(y.shape[0]):
            if side == 0:
                partials[axis, j] = work.residual[axis, j]
            else:
                value = (partials[axis, j] - work.residual[axis, j]) / (D(2) * h)
                if not wp.isfinite(value):
                    return
                partials[axis, j] = value
    valid[axis] = True


def _vertex_partials(factor):
    base = factor.mapping.data
    y = factor.parameters
    device = y.device
    n = base.w.size
    axes = 2 * n
    partials = wp.empty((axes, y.size), dtype=D, device=device)
    if y.size:
        order, width = base.q.shape
        work = _VertexWorkspace()
        work.w = wp.empty((axes, n), dtype=C, device=device)
        work.z = wp.empty_like(work.w)
        work.beta = wp.empty((axes, width // 2 - 1), dtype=D, device=device)
        work.q = wp.empty((axes, order, width), dtype=D, device=device)
        work.off_diagonal = wp.empty((axes, order, width // 2), dtype=D, device=device)
        work.residual = wp.empty_like(partials)
        valid = wp.empty(axes, dtype=bool, device=device)
        wp.launch(_vertex_partials_kernel, axes, inputs=[base, y, factor.step, work, partials, valid], device=device)
        if not valid.numpy().all():
            raise ArithmeticError("A coordinate perturbation produced invalid geometry or nonfinite partials")
    return partials


@wp.struct
class ParameterAdjointData:
    """Hold a shared linearization and private workspace for one parameter pullback."""

    lu: wp.array2d[D]
    pivots: wp.array[int]
    partials: wp.array2d[D]
    dual: wp.array[D]
    dw: wp.array[C]
    status: wp.array[int]


@wp.func
def parameter_vjp(data: ParameterAdjointData, seed: wp.array[D]):
    """Pull a real seed back to the vertices in one thread and return success.

    Each simultaneous caller needs its own ParameterAdjointData. The input
    must have one component per solved real parameter. On success, data.dw
    holds (dL/dx, dL/dy) for each vertex in mapping.polygon order. A failed
    pullback fills data.dw with NaN and sets data.status[0] to a nonzero code.
    """
    n = data.dual.shape[0]
    data.status[0] = 3
    for i in range(data.dw.shape[0]):
        data.dw[i] = C(D(wp.nan))
    if seed.shape[0] != n:
        return False
    for i in range(n):
        if not wp.isfinite(seed[i]):
            return False
        data.dual[i] = seed[i]
    data.status[0] = 4
    # P F_y = L U, so solve U^T L^T P lambda = seed. Undo row
    # interchanges in reverse order after both triangular solves.
    for i in range(n):
        value = data.dual[i]
        for j in range(i):
            value -= data.lu[j, i] * data.dual[j]
        data.dual[i] = value / data.lu[i, i]
    for i in range(n - 1, -1, -1):
        value = data.dual[i]
        for j in range(i + 1, n):
            value -= data.lu[j, i] * data.dual[j]
        if not wp.isfinite(value):
            return False
        data.dual[i] = value
    for i in range(n - 1, -1, -1):
        pivot = data.pivots[i]
        saved = data.dual[i]
        data.dual[i] = data.dual[pivot]
        data.dual[pivot] = saved
    for i in range(data.dw.shape[0]):
        gradient = C()
        for j in range(n):
            gradient -= data.dual[j] * C(data.partials[2 * i, j], data.partials[2 * i + 1, j])
        if not wp.isfinite(gradient):
            for k in range(i):
                data.dw[k] = C(D(wp.nan))
            return False
        data.dw[i] = gradient
    data.status[0] = 0
    return True


@wp.kernel(enable_backward=False)
def _pullback_kernel(data: ParameterAdjointData, seed: wp.array[D]):
    parameter_vjp(data, seed)


class ParameterAdjoint:
    """Store a parameter pullback for asynchronous reuse with different seeds."""

    def __init__(self, factor, seed):
        self._factor = factor
        self._validate(seed)
        if factor._vertex_partials is None:
            factor._vertex_partials = _vertex_partials(factor)
        data = ParameterAdjointData()
        data.lu = factor._lu
        data.pivots = factor._pivots
        data.partials = factor._vertex_partials
        data.dual = wp.empty_like(factor.parameters)
        data.dw = wp.empty_like(factor.mapping.data.w)
        data.status = wp.empty(1, dtype=int, device=seed.device)
        self.data = data
        self.update(seed)
        code = int(data.status.numpy()[0])
        if code == 3:
            raise ValueError("Parameter cotangents must be finite")
        if code:
            raise ArithmeticError("The parameter pullback produced a nonfinite value")

    def _validate(self, seed):
        y = self._factor.parameters
        if not isinstance(seed, wp.array) or seed.dtype != D or seed.shape != y.shape or seed.device != y.device:
            raise ValueError("Expected one float64 cotangent per parameter on the map device")

    def update(self, seed):
        """Refresh the vertex gradients for a float64 seed during capture or asynchronous execution.

        Keep this object and the input array alive across graph replays.
        Check data.status[0] before consuming data.dw. Zero means success.
        """
        self._validate(seed)
        wp.launch(_pullback_kernel, 1, inputs=[self.data, seed], device=seed.device)

    def numpy(self):
        """Return a snapshot of the complex vertex gradients in mapping.polygon order."""
        return to_numpy(self.data.dw).copy()
