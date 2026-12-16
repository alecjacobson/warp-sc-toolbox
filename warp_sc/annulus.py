"""Schwarz–Christoffel maps of annuli to bounded, doubly connected regions.

Port of the annulus routines in sc-toolbox-cpp. Boundary arrays store the
outer polygon first, then the inner one, both in counterclockwise order.
"""

import numpy as np
import warp as wp

from .broyden import nesolve
from .core import PI, Polygon, as_complex, cexp, cis, clog, div, mul, scqdata, to_numpy

_ZERO = wp.constant(wp.float64(0))
_HALF = wp.constant(wp.float64(0.5))
_ONE = wp.constant(wp.float64(1))
_TWO = wp.constant(wp.float64(2))
_NAN = wp.constant(wp.float64(float("nan")))


@wp.struct
class _Theta:
    u: wp.float64
    c: wp.vec2d
    terms: int
    vary: wp.float64
    dlam: wp.float64


@wp.struct
class AnnulusData:
    """Hold the solved map on device for scalar queries in user kernels."""

    m: int
    vertex: wp.array[wp.vec2d]
    beta: wp.array[wp.float64]
    qdata: wp.array2d[wp.float64]
    prevertex: wp.array[wp.vec2d]
    phi: wp.array[wp.float64]
    theta: wp.array[_Theta]
    powers: wp.array[wp.float64]


@wp.kernel(enable_backward=False)
def _adjust_weights(q: wp.array2d[wp.float64], beta: wp.array[wp.float64]):
    i, j = wp.tid()
    # Remove the singular weight already in the theta product.
    q[i, j + beta.shape[0] + 1] *= wp.pow(_ONE + q[i, j], -beta[j])


@wp.func
def _transform(state: AnnulusData, x: wp.array[wp.float64]):
    # xwtran parameterizes angular spacings by ratios. Rationalize the
    # quadratic root so that it stays finite at x[0] = 0 and near u = .98.
    a = x[0]
    theta = _Theta()
    theta.u = _HALF + wp.float64(0.4608) * a / (_TWO + wp.sqrt(wp.float64(0.9216) * a * a + wp.float64(4)))
    theta.c = wp.vec2d(x[1], x[2])
    m = state.m
    n = state.vertex.shape[0] - m
    t = PI * x[n + 2]
    rotation = PI * t / (_ONE + wp.sqrt(_ONE + t * t))
    for boundary in range(2):
        count = m
        start = int(0)
        offset = n + 2
        angle = wp.float64(0)
        radius = wp.float64(1)
        if boundary == 1:
            count = n
            start = m
            offset = int(2)
            angle = rotation
            radius = theta.u
        state.phi[start + count - 1] = angle
        state.prevertex[start + count - 1] = radius * cis(angle)
        spacing = wp.float64(1)
        total = spacing
        for j in range(1, count):
            spacing /= wp.exp(x[offset + j])
            total += spacing
        spacing = _TWO * PI / total
        for j in range(count - 1):
            if j > 0:
                spacing /= wp.exp(x[offset + j])
            angle += spacing
            state.phi[start + j] = angle
            state.prevertex[start + j] = radius * cis(angle)

    # For large moduli use the modular transformation of the theta series.
    u = theta.u
    if u >= wp.float64(0.63):
        theta.dlam = -wp.log(u) / PI
        theta.vary = wp.exp(-PI / theta.dlam)
    else:
        terms = int(8)
        if u < wp.float64(0.06):
            terms = 3
        elif u < wp.float64(0.19):
            terms = 4
        elif u < wp.float64(0.33):
            terms = 5
        elif u < wp.float64(0.45):
            terms = 6
        elif u < wp.float64(0.55):
            terms = 7
        theta.terms = terms
        for j in range(terms):
            state.powers[j] = wp.pow(u, wp.float64((j + 1) * (j + 1)))
    state.theta[0] = theta


@wp.func
def _wtheta(theta: _Theta, powers: wp.array[wp.float64], w: wp.vec2d):
    one = wp.vec2d(_ONE, _ZERO)
    if theta.terms > 0:
        value = one
        power = -w
        for j in range(theta.terms):
            value += powers[j] * (power + div(one, power))
            power = mul(power, -w)
        return value
    log_w = clog(-w)
    wt = wp.vec2d(log_w[1], -log_w[0])
    gaussian = cexp((-wp.float64(0.25) / (PI * theta.dlam)) * mul(wt, wt)) / wp.sqrt(theta.dlam)
    if theta.u >= wp.float64(0.94):
        return gaussian
    y = wt / theta.dlam
    return mul(gaussian, one + theta.vary * (cexp(y) + cexp(-y)))


@wp.func
def _wprod(state: AnnulusData, w: wp.vec2d):
    theta = state.theta[0]
    value = wp.vec2d()
    for j in range(state.prevertex.shape[0]):
        v = state.prevertex[j]
        arg = wp.vec2d()
        if j < state.m:
            arg = div(w, theta.u * v)
        else:
            arg = div(theta.u * w, v)
        value += state.beta[j] * clog(_wtheta(theta, state.powers, arg))
    return cexp(value)


@wp.func
def annulus_derivative(state: AnnulusData, w: wp.vec2d):
    """Return the complex derivative at a point inside the canonical annulus."""
    return mul(state.theta[0].c, _wprod(state, w))


@wp.func
def _integrate(
    state: AnnulusData,
    a: wp.vec2d,
    angle_a: wp.float64,
    index_a: int,
    b: wp.vec2d,
    angle_b: wp.float64,
    index_b: int,
    radius: wp.float64,
):
    # Radius zero denotes a straight line, otherwise take the specified arc.
    # Split at the midpoint and quarter points. Integrate *away* from each
    # possible singularity using the respective Gauss–Jacobi rule.
    plain = state.prevertex.shape[0]
    arc = radius > _ZERO
    result = wp.vec2d()
    # Use a dynamic range to avoid replicating the quadrature loop on GPU.
    parts = int(4)
    for part in range(parts):
        start = (a + b) * _HALF
        phase = (angle_a + angle_b) * _HALF
        if arc:
            start = radius * cis(phase)
        index = plain
        end = a
        end_phase = angle_a
        if part >= 2:
            end = b
            end_phase = angle_b
        finish = (start + end) * _HALF
        finish_phase = (phase + end_phase) * _HALF
        if arc:
            finish = radius * cis(finish_phase)
        if part == 0 or part == 2:
            index = index_a if part == 0 else index_b
            start = end
            phase = end_phase
        sign = _ONE if part == 0 or part == 3 else -_ONE
        for _ in range(10000):
            distance = wp.length(finish - start)
            if distance == _ZERO:
                break
            nearest = wp.float64(2)
            for j in range(plain):
                d = wp.length(state.prevertex[j] - start)
                if d >= wp.float64(1e-15):
                    nearest = wp.min(nearest, d)
            fraction = wp.min(_ONE, nearest / distance)
            angle = phase + fraction * (finish_phase - phase)
            stop = start + fraction * (finish - start)
            half = (stop - start) * _HALF
            mid = (stop + start) * _HALF
            if arc:
                stop = radius * cis(angle)
                half = wp.vec2d(_ZERO, (angle - phase) * _HALF)
            integral = wp.vec2d()
            for k in range(state.qdata.shape[0]):
                node = state.qdata[k, index]
                weight = state.qdata[k, index + plain + 1]
                w = mid + half * node
                if arc:
                    w = radius * cis((angle + phase) * _HALF + half[1] * node)
                value = _wprod(state, w)
                if arc:
                    value = mul(w, value)
                integral += weight * value
            result += sign * mul(half, integral)
            if fraction == _ONE:
                break
            if wp.length(stop - start) == _ZERO or not wp.isfinite(distance) or _ == 9999:
                return wp.vec2d(_NAN, _NAN)
            start = stop
            phase = angle
            index = plain
    return result


@wp.func
def _edge(state: AnnulusData, i: int, j: int, radius: wp.float64):
    phase = state.phi[i]
    if state.phi[j] < phase:
        phase -= _TWO * PI
    return _integrate(state, state.prevertex[i], phase, i, state.prevertex[j], state.phi[j], j, radius)


@wp.func
def _bridge(state: AnnulusData):
    i = state.m - 1
    j = state.vertex.shape[0] - 1
    return _integrate(state, state.prevertex[i], _ZERO, i, state.prevertex[j], _ZERO, j, _ZERO)


@wp.func
def _seed(state: AnnulusData, x: wp.array[wp.float64]):
    m = state.m
    n = state.vertex.shape[0] - m
    x[0] = _TWO - _ONE / wp.float64(0.46)
    x[n + 2] = _ONE / wp.float64(3.9) - _ONE / wp.float64(4.1)
    # Keep the initial angles ordered for larger polygons as well.
    for boundary in range(2):
        count = m
        offset = n + 2
        shift = int(0)
        if boundary == 1:
            count = n
            offset = int(2)
            shift = 1
        avg = _TWO * PI / wp.float64(count)
        eps = wp.min(wp.float64(0.0001), avg / wp.float64(count * count))
        for j in range(1, count):
            first = avg + wp.float64(j - 1 + shift) * eps
            second = first + eps
            if j == count - 1:
                second = _TWO * PI - wp.float64(count - 1) * (avg + wp.float64(count - 2 + 2 * shift) * eps * _HALF)
            x[offset + j] = wp.log(first / second)
    _transform(state, x)
    c = div(state.vertex[m + n - 1] - state.vertex[m - 1], _bridge(state))
    x[1] = c[0]
    x[2] = c[1]


@wp.kernel(enable_backward=False)
def _initial_guess(state: AnnulusData, x: wp.array[wp.float64]):
    _seed(state, x)


@wp.func(inline=False)
def _residual_component(state: AnnulusData, task: int):
    """Return the offset, vector flag and residual for one side or bridge."""
    m = state.m
    total = state.vertex.shape[0]
    n = total - m
    c = state.theta[0].c
    u = state.theta[0].u
    # Use all inner edges, the first m-2 outer edges and one bridge.
    # The first edge of each component fixes orientation and length.
    if task < total - 2:
        outer = task < m - 2
        k = task if outer else task - (m - 2)
        j = k if outer else m + k
        previous = j - 1
        if k == 0:
            previous = m - 1 if outer else total - 1
        offset = n + 3 if outer else 0
        radius = _ONE if outer else u
        edge = state.vertex[j] - state.vertex[previous]
        image = mul(c, _edge(state, previous, j, radius))
        if k == 0:
            return offset, True, edge - image
        return offset + 1 + k, False, wp.vec2d(wp.length(edge) - wp.length(image), _ZERO)

    # The straight segment between components may cross the hole. In
    # that case go radially inward and continue around the inner circle.
    angle = state.phi[total - 1]
    integral = wp.vec2d()
    if wp.cos(angle) >= u:
        integral = _bridge(state)
    else:
        pivot = wp.vec2d(u, _ZERO)
        line = _integrate(state, state.prevertex[m - 1], _ZERO, m - 1, pivot, _ZERO, total, _ZERO)
        arc = _integrate(state, pivot, _ZERO, total, state.prevertex[total - 1], angle, total - 1, u)
        integral = line + arc
    error = state.vertex[total - 1] - state.vertex[m - 1] - mul(c, integral)
    return n + 1, True, error


@wp.func
def _residual(state: AnnulusData, x: wp.array[wp.float64], out: wp.array[wp.float64]):
    _transform(state, x)
    for task in range(state.vertex.shape[0] - 1):
        offset, pair, error = _residual_component(state, task)
        out[offset] = error[0]
        if pair:
            out[offset + 1] = error[1]


@wp.kernel(enable_backward=False)
def _finalize(state: AnnulusData, x: wp.array[wp.float64]):
    _transform(state, x)


@wp.func
def _nearest(points: wp.array[wp.vec2d], query: wp.vec2d):
    nearest = int(0)
    distance = wp.float64(wp.inf)
    for j in range(points.shape[0]):
        d = wp.length(points[j] - query)
        if d < distance:
            nearest = j
            distance = d
    return nearest


@wp.func
def annulus_map(state: AnnulusData, w: wp.vec2d):
    """Map one annulus point to the polygon, returning NaN outside the annulus."""
    u = state.theta[0].u
    radius = wp.length(w)
    slack = wp.float64(1e-15)
    if radius < u - slack or radius > _ONE + slack or not wp.isfinite(radius):
        return wp.vec2d(_NAN, _NAN)
    total = state.vertex.shape[0]
    outer = wp.abs(radius - _ONE) < slack
    point = w
    if outer:
        # Avoid following the singular outer boundary, where arcs can
        # cross intermediate prevertices. Use the middle circle instead.
        radius = (_ONE + u) * _HALF
        point = radius * w
    idx = _nearest(state.prevertex, point)
    start = state.prevertex[idx]
    phase = state.phi[idx]
    pivot = radius * cis(phase)
    if outer or wp.abs(radius - u) < slack:
        exact = _nearest(state.prevertex, w)
        if wp.length(state.prevertex[exact] - w) < slack:
            return state.vertex[exact]
    integral = wp.vec2d()
    initial = idx
    if wp.length(pivot - start) >= slack:
        integral = _integrate(state, start, _ZERO, idx, pivot, _ZERO, total, _ZERO)
        initial = total
    if wp.length(pivot - point) >= slack:
        angle = wp.atan2(point[1], point[0])
        angle += _TWO * PI * wp.round((phase - angle) / (_TWO * PI))
        integral += _integrate(state, pivot, phase, initial, point, angle, total, radius)
    if outer:
        integral += _integrate(state, point, _ZERO, total, w, _ZERO, total, _ZERO)
    return state.vertex[idx] + mul(state.theta[0].c, integral)


@wp.func
def _project(w: wp.vec2d, u: wp.float64):
    radius = wp.length(w)
    if radius == _ZERO:
        return wp.vec2d((_ONE + u) * _HALF, _ZERO)
    if radius > _ONE:
        return w / (radius + (radius - _ONE))
    if radius < u:
        return w * (u / radius)
    return w


@wp.func
def annulus_inverse_map(state: AnnulusData, z: wp.vec2d):
    """Invert one point, returning NaN for vertices and failed Newton iterations."""
    idx = _nearest(state.vertex, z)
    if z == state.vertex[idx] or not wp.isfinite(z):
        return wp.vec2d(_NAN, _NAN)
    u = state.theta[0].u
    total = state.vertex.shape[0]
    # Continue from the edge preceding the nearest vertex. If continuation
    # crosses a corner, retry from mid-circle points instead of recursing.
    for attempt in range(total + 1):
        w = wp.vec2d()
        if attempt == 0:
            previous = idx - 1
            if idx == 0:
                previous = state.m - 1
            elif idx == state.m:
                previous = total - 1
            w = _HALF * (state.prevertex[previous] + state.prevertex[idx])
            if idx >= state.m:
                w = u * wp.normalize(w)
            w = _project(w, u)
            increment = (z - annulus_map(state, w)) / wp.float64(20)
            for _ in range(20):
                w += div(increment, annulus_derivative(state, w))
            w = _project(w, u)
        else:
            seed = (idx + attempt - 1) % total
            w = ((_ONE + u) * _HALF) * cis(state.phi[seed])
        for _ in range(16):
            error = z - annulus_map(state, w)
            if not wp.isfinite(error):
                break
            if wp.length(error) < wp.float64(1e-9):
                return w
            w = _project(w + div(error, annulus_derivative(state, w)), u)
    return wp.vec2d(_NAN, _NAN)


@wp.kernel(enable_backward=False)
def _evaluate(state: AnnulusData, points: wp.array[wp.vec2d], operation: int, values: wp.array[wp.vec2d]):
    i = wp.tid()
    if operation == 0:
        values[i] = annulus_map(state, points[i])
    elif operation == 1:
        values[i] = annulus_inverse_map(state, points[i])
    else:
        values[i] = annulus_derivative(state, points[i])


def _qinit(beta, order, device):
    q = scqdata(beta, order, device)
    exponents = wp.array(beta, dtype=wp.float64, device=device)
    wp.launch(_adjust_weights, (order, len(beta)), inputs=[q, exponents], device=device)
    return q, exponents


class AnnulusMap:
    """Map an annulus to the region between two bounded polygons.

    Args:
        outer: Outer polygon enclosing the region.
        inner: Polygon strictly inside the outer polygon, bounding the hole.
        device: Warp device on which to solve and query. Defaults to the outer polygon's device.
    """

    def __init__(self, outer: Polygon, inner: Polygon, device=None):
        if outer.is_inf or inner.is_inf:
            raise ValueError("AnnulusMap requires bounded polygons")
        if len(outer) < 3 or len(inner) < 3:
            raise ValueError("Each annulus boundary needs at least three vertices")
        self.device = wp.get_device(device) if device is not None else outer.device
        self.M, self.N = len(outer), len(inner)
        count = self.M + self.N
        self._vertices = np.concatenate([outer.vertex, inner.vertex])
        beta = np.concatenate([outer.angle - 1, 1 - inner.angle])
        if np.any(beta <= -1):
            raise ValueError("AnnulusMap requires positive interior angles in the mapped region")
        state = AnnulusData()
        state.m = self.M
        state.vertex = as_complex(self._vertices, self.device)
        state.qdata, state.beta = _qinit(beta, 8, self.device)
        state.prevertex = wp.empty(count, dtype=wp.vec2d, device=self.device)
        state.phi = wp.empty(count, dtype=wp.float64, device=self.device)
        state.theta = wp.empty(1, dtype=_Theta, device=self.device)
        state.powers = wp.empty(8, dtype=wp.float64, device=self.device)
        x = wp.zeros(count + 2, dtype=wp.float64, device=self.device)
        wp.launch(_initial_guess, 1, inputs=[state, x], device=self.device)
        nesolve(_residual, state, x, tol=1e-8, maxiter=1300, digits=8)
        wp.launch(_finalize, 1, inputs=[state, x], device=self.device)
        self.data = state

    @property
    def u(self):
        """Return the inner radius of the canonical annulus."""
        return float(self.data.theta.numpy()["u"][0])

    @property
    def constant(self):
        """Return the complex multiplier of the theta product."""
        return complex(*self.data.theta.numpy()["c"][0])

    @property
    def w0(self):
        """Return the outer prevertices."""
        return to_numpy(self.data.prevertex)[: self.M]

    @property
    def w1(self):
        """Return the inner prevertices."""
        return to_numpy(self.data.prevertex)[self.M :]

    @property
    def phi0(self):
        """Return the outer prevertex angles."""
        return self.data.phi.numpy()[: self.M]

    @property
    def phi1(self):
        """Return the inner prevertex angles."""
        return self.data.phi.numpy()[self.M :]

    @property
    def qwork(self):
        """Return the quadrature table in the original toolbox order."""
        return self.data.qdata.numpy().T.ravel()

    def _device_query(self, inputs, operation):
        if inputs.dtype != wp.vec2d or inputs.ndim != 1 or inputs.device != self.device:
            raise ValueError("Expected a flat Warp vec2d array on the map device")
        if operation not in (0, 1, 2):
            raise ValueError("Unknown annulus query operation")
        values = wp.empty_like(inputs)
        if inputs.size:
            wp.launch(_evaluate, inputs.size, inputs=[self.data, inputs, operation, values], device=self.device)
        return values

    def _query(self, points, operation):
        values = self._device_query(as_complex(points, self.device), operation)
        result = to_numpy(values).reshape(np.shape(points))
        if operation == 1 and np.isnan(result).any():
            failures = np.asarray(points)[np.isnan(result)]
            if np.isin(failures, self._vertices).any():
                raise ValueError("AnnulusMap cannot invert a polygon vertex")
            raise ArithmeticError("AnnulusMap inverse did not converge")
        return result.item() if result.ndim == 0 else result

    def eval(self, w):
        """Map annulus points to the polygon, returning NaN outside the annulus."""
        return self._query(w, 0)

    def evalinv(self, z):
        """Invert polygon points, raising ValueError at a polygon vertex."""
        return self._query(z, 1)

    def evaldiff(self, w):
        """Evaluate the complex derivative in the annulus interior."""
        return self._query(w, 2)
