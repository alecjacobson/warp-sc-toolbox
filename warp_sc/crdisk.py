"""Cross-ratio disk maps in double precision.

The parameter problem uses a different embedding of the prevertices for
each diagonal of the constrained Delaunay triangulation. A solved map
retains these charts and their Möbius changes of coordinates. Evaluating
one point requires no traversal stack or other per-query scratch storage.
"""

import math

import numpy as np
import warp as wp

from .broyden import nesolve
from .core import EPS, Polygon, as_complex, cexp, clog, conj, div, mul, scqdata, to_numpy
from .crgeometry import QGraph, _area, _quadrilaterals
from .fix import scfix
from .transforms import moebius3


@wp.struct
class CrDiskData:
    w: wp.array[wp.vec2d]
    beta: wp.array[wp.float64]
    quads: wp.array[wp.vec4i]
    qdat: wp.array2d[wp.float64]
    z: wp.array2d[wp.vec2d]
    aff: wp.array2d[wp.vec2d]
    transform: wp.array2d[wp.vec2d]


@wp.struct
class _Parameters:
    data: CrDiskData
    target: wp.array[wp.vec2d]
    raw: wp.array2d[wp.vec2d]
    error: wp.array[wp.float64]


@wp.func
def _one():
    return wp.vec2d(wp.float64(1), wp.float64(0))


@wp.func
def _nan():
    return wp.vec2d(wp.float64(wp.nan), wp.float64(wp.nan))


@wp.func
def _integrand(
    z: wp.array[wp.vec2d],
    beta: wp.array[wp.float64],
    point: wp.vec2d,
    singularity: int,
):
    exponent = wp.vec2d()
    for i in range(z.shape[0]):
        if wp.abs(beta[i]) >= EPS:
            term = _one() - div(point, z[i])
            if i == singularity:
                term = wp.normalize(term)
            exponent += beta[i] * clog(term)
    return cexp(exponent)


@wp.func
def crquad(
    z: wp.array[wp.vec2d],
    beta: wp.array[wp.float64],
    qdat: wp.array2d[wp.float64],
    point: wp.vec2d,
    singularity: int,
):
    """Integrate from point to zero with a zero-based singularity index, or -1 for none."""
    if wp.length(point) <= EPS:
        return wp.vec2d()
    n = z.shape[0]
    distance = wp.float64(1)
    for i in range(n):
        if i != singularity and wp.abs(beta[i]) >= EPS:
            distance = wp.min(distance, wp.length(z[i] - point))
    panels = wp.max(1, int(wp.ceil(-wp.log(wp.max(distance, EPS)) / wp.log(wp.float64(2)))))
    value = wp.vec2d()
    start = point
    for j in range(panels):
        end = point * (wp.float64(1) - wp.pow(wp.float64(2), wp.float64(1 + j - panels)))
        half = (end - start) * wp.float64(0.5)
        col = n
        index = int(-1)
        scale = wp.float64(1)
        if j == 0 and singularity >= 0:
            index = singularity
            col = singularity
            scale = wp.pow(wp.length(half), beta[index])
        panel = wp.vec2d()
        previous = start
        for i in range(qdat.shape[0]):
            node = half * qdat[i, col] + (start + end) * wp.float64(0.5)
            if node == previous:
                panel = wp.vec2d()
                break
            previous = node
            panel += qdat[i, col + n + 1] * _integrand(z, beta, node, index)
        value += scale * mul(half, panel)
        start = end
    return value


@wp.func
def crossrat(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, d: wp.vec2d):
    """Compute the complex cross ratio in toolbox vertex order."""
    return div(mul(b - a, d - c), mul(c - b, a - d))


@wp.func
def _embed(
    x: wp.array[wp.float64],
    quads: wp.array[wp.vec4i],
    root: int,
    z: wp.array[wp.vec2d],
):
    # Fix this chart's four corners. Along any adjacent diagonal exactly
    # three vertices are known. The cross ratio then determines the fourth.
    for i in range(z.shape[0]):
        z[i] = wp.vec2d()
    r = wp.exp(x[root])
    f = wp.sqrt(wp.float64(1) / (r + wp.float64(1)))
    g = wp.sqrt(r / (r + wp.float64(1)))
    ids = quads[root]
    z[ids[0]] = wp.vec2d(-f, -g)
    z[ids[1]] = wp.vec2d(-f, g)
    z[ids[2]] = wp.vec2d(f, g)
    z[ids[3]] = wp.vec2d(f, -g)
    count = int(4)
    while count < z.shape[0]:
        before = int(count)
        for e in range(quads.shape[0]):
            v = quads[e]
            if z[v[0]] == wp.vec2d() or z[v[2]] == wp.vec2d():
                continue
            if z[v[1]] == wp.vec2d():
                v = wp.vec4i(v[2], v[3], v[0], v[1])
            if z[v[1]] == wp.vec2d() or wp.length_sq(z[v[3]]) > wp.float64(0):
                continue
            a = z[v[0]]
            b = z[v[1]]
            c = z[v[2]]
            if wp.length(b - a) < wp.float64(5) * EPS:
                z[v[3]] = b
            else:
                factor = div(-wp.exp(x[e]) * (c - b), b - a)
                z[v[3]] = wp.normalize(div(c + mul(factor, a), _one() + factor))
            count += 1
        if count == before:
            break


@wp.kernel(enable_backward=False)
def _initialize_kernel(s: _Parameters, x: wp.array[wp.float64]):
    k = wp.tid()
    v = s.data.quads[k]
    w = s.data.w
    s.target[k] = crossrat(w[v[0]], w[v[1]], w[v[2]], w[v[3]])
    x[k] = wp.log(wp.length(s.target[k]))


@wp.func
def _residual(s: _Parameters, x: wp.array[wp.float64], out: wp.array[wp.float64]):
    m = s.data
    for k in range(m.quads.shape[0]):
        _embed(x, m.quads, k, m.z[k])
        v = m.quads[k]
        for j in range(4):
            i = v[j]
            s.raw[k, j] = -crquad(m.z[k], m.beta, m.qdat, m.z[k, i], i)
        ratio = crossrat(s.raw[k, 0], s.raw[k, 1], s.raw[k, 2], s.raw[k, 3])
        s.error[k] = wp.length(ratio - s.target[k])
        out[k] = wp.log(wp.length(div(ratio, s.target[k])))


@wp.func
def _lookup(v: wp.vec4i, index: int) -> int:
    for i in range(4):
        if v[i] == index:
            return i
    return -1


@wp.func
def _shared(v: wp.vec4i, w: wp.vec4i) -> wp.vec3i:
    indices = wp.vec3i(-1, -1, -1)
    count = int(0)
    for i in range(4):
        if count < 3 and _lookup(w, v[i]) >= 0:
            indices[count] = i
            count += 1
    return indices


@wp.func
def _affine(s: _Parameters) -> bool:
    # Anchor the first side exactly. Fit each neighboring chart to the
    # three shared images in the complex least-squares sense.
    m = s.data
    n = m.quads.shape[0]
    found = bool(False)
    for k in range(n):
        m.aff[k, 0] = wp.vec2d()
        a = _lookup(m.quads[k], 0)
        b = _lookup(m.quads[k], 1)
        if a >= 0 and b >= 0 and not found:
            m.aff[k, 0] = div(m.w[1] - m.w[0], s.raw[k, b] - s.raw[k, a])
            m.aff[k, 1] = m.w[0] - mul(m.aff[k, 0], s.raw[k, a])
            found = True
    if not found:
        return False
    count = int(1)
    while count < n:
        before = int(count)
        for k in range(n):
            if wp.length_sq(m.aff[k, 0]) > wp.float64(0):
                continue
            for p in range(n):
                if m.aff[p, 0] == wp.vec2d():
                    continue
                common = _shared(m.quads[k], m.quads[p])
                if common[2] < 0:
                    continue
                sx = wp.vec2d()
                sy = wp.vec2d()
                sxy = wp.vec2d()
                sxx = wp.float64(0)
                for i in range(3):
                    j = common[i]
                    x = s.raw[k, j]
                    y = s.raw[p, _lookup(m.quads[p], m.quads[k][j])]
                    sx += x
                    sy += y
                    sxy += mul(conj(x), y)
                    sxx += wp.length_sq(x)
                three = wp.float64(3)
                linear = (three * sxy - mul(conj(sx), sy)) / (three * sxx - wp.length_sq(sx))
                translation = (sy - mul(linear, sx)) / three
                m.aff[k, 0] = mul(linear, m.aff[p, 0])
                m.aff[k, 1] = mul(translation, m.aff[p, 0]) + m.aff[p, 1]
                count += 1
                break
        if before == count:
            return False
    return True


@wp.func
def _local_map(m: CrDiskData, q: int, z: wp.vec2d):
    index = int(-1)
    for i in range(m.w.shape[0]):
        if wp.length(m.z[q, i] - z) < wp.float64(10) * EPS:
            index = i
            break
    integral = crquad(m.z[q], m.beta, m.qdat, z, index)
    return m.aff[q, 1] - mul(m.aff[q, 0], integral)


@wp.func
def _local_derivative(m: CrDiskData, q: int, z: wp.vec2d):
    return mul(m.aff[q, 0], _integrand(m.z[q], m.beta, z, -1))


@wp.func
def _local_inverse(m: CrDiskData, q: int, point: wp.vec2d):
    # Follow the inverse differential equation from the chart center.
    # Midpoint steps provide an initial iterate, then use Newton refinement.
    z = wp.vec2d()
    step = (point - m.aff[q, 1]) / wp.float64(8)
    for i in range(8):
        mid = z + wp.float64(0.5) * div(step, _local_derivative(m, q, z))
        z += div(step, _local_derivative(m, q, mid))
    if wp.length(z) > wp.float64(1):
        z = wp.normalize(z)
    scale = wp.max(wp.length(m.aff[q, 0]), wp.length(point))
    for i in range(16):
        residual = point - _local_map(m, q, z)
        if wp.length(residual) <= wp.float64(1e-14) * scale:
            return z
        z += div(residual, _local_derivative(m, q, z))
    if wp.length(point - _local_map(m, q, z)) < wp.float64(1e-10) * scale:
        return z
    return _nan()


@wp.func
def _transforms(m: CrDiskData) -> bool:
    # Normalize the first chart to put the barycenter of its first
    # triangle at the origin and the final prevertex at 1.
    v = m.quads[0]
    center = (m.w[v[0]] + m.w[v[1]] + m.w[v[2]]) / wp.float64(3)
    zc = _local_inverse(m, 0, center)
    if not wp.isfinite(zc) or wp.length(zc) >= wp.float64(1):
        return False
    last = m.z[0, m.w.shape[0] - 1]
    phase = wp.normalize(div(_one() - mul(conj(zc), last), last - zc))
    t = m.transform
    t[0, 0] = _one()
    t[0, 1] = mul(zc, phase)
    t[0, 2] = conj(zc)
    t[0, 3] = phase

    # Compose the Möbius maps between adjacent charts once at solve time.
    # The three shared prevertices determine each change of coordinates.
    count = int(1)
    n = m.quads.shape[0]
    while count < n:
        before = int(count)
        for q in range(1, n):
            if wp.length_sq(t[q, 3]) > wp.float64(0):
                continue
            for p in range(n):
                if t[p, 3] == wp.vec2d():
                    continue
                common = _shared(m.quads[q], m.quads[p])
                if common[2] < 0:
                    continue
                i = m.quads[q][common[0]]
                j = m.quads[q][common[1]]
                k = m.quads[q][common[2]]
                a = m.z[p, i]
                b = m.z[p, j]
                c = m.z[p, k]
                u = m.z[q, i]
                y = m.z[q, j]
                w = m.z[q, k]
                ab, aa, bb, ba = moebius3(a, b, c, u, y, w)
                for h in range(2):
                    t[q, h] = mul(aa, t[p, h]) + mul(ab, t[p, h + 2])
                    t[q, h + 2] = mul(ba, t[p, h]) + mul(bb, t[p, h + 2])
                normalizer = t[q, 3]
                if not wp.isfinite(normalizer) or normalizer == wp.vec2d():
                    return False
                for h in range(4):
                    t[q, h] = div(t[q, h], normalizer)
                count += 1
                break
        if count == before:
            return False
    return True


@wp.kernel(enable_backward=False)
def _finish_kernel(
    s: _Parameters,
    x: wp.array[wp.float64],
    q8: wp.array2d[wp.float64],
    ratios: wp.array[wp.float64],
    accuracy: wp.array[wp.float64],
):
    _residual(s, x, ratios)
    error = wp.float64(0)
    for i in range(x.shape[0]):
        ratios[i] = wp.exp(x[i])
        error = wp.max(error, s.error[i])
    accuracy[0] = wp.float64(wp.nan)
    if _affine(s):
        m = s.data
        # crfixwc uses eight nodes, independently of the solve tolerance.
        m.qdat = q8
        if _transforms(m):
            accuracy[0] = error


@wp.func
def _spread(m: CrDiskData, point: wp.vec2d):
    # The smallest modulus selects the least crowded chart at point.
    t = m.transform
    best = wp.float64(wp.inf)
    selected = int(0)
    z = wp.vec2d()
    for q in range(t.shape[0]):
        numerator = mul(t[q, 0], point) + t[q, 1]
        denominator = mul(t[q, 2], point) + t[q, 3]
        local = div(numerator, denominator)
        if wp.length_sq(local) < best:
            best = wp.length_sq(local)
            selected = q
            z = local
    return selected, z


@wp.func
def crmap(m: CrDiskData, point: wp.vec2d) -> wp.vec2d:
    """Map one point in the closed disk to the polygon. Return NaN outside."""
    if not wp.isfinite(point) or wp.length(point) > wp.float64(1) + EPS:
        return _nan()
    q, z = _spread(m, point)
    return _local_map(m, q, z)


@wp.func
def crderiv(m: CrDiskData, point: wp.vec2d) -> wp.vec2d:
    """Evaluate the complex derivative at one point in the disk."""
    q, z = _spread(m, point)
    t = m.transform
    numerator = mul(t[q, 0], t[q, 3]) - mul(t[q, 1], t[q, 2])
    denominator = mul(t[q, 2], point) + t[q, 3]
    return mul(div(numerator, mul(denominator, denominator)), _local_derivative(m, q, z))


@wp.func
def _contains(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d, point: wp.vec2d):
    # Clockwise triangle, including the diagonal common to both halves.
    margin = EPS * (wp.length_sq(b - a) + wp.length_sq(c - a))
    return _area(b - a, point - a) <= margin and _area(c - b, point - b) <= margin and _area(a - c, point - c) <= margin


@wp.func
def crinvmap(m: CrDiskData, point: wp.vec2d) -> wp.vec2d:
    """Find the preimage of one point. Return NaN outside or on nonconvergence."""
    for q in range(m.quads.shape[0]):
        v = m.quads[q]
        a = m.w[v[0]]
        b = m.w[v[1]]
        c = m.w[v[2]]
        d = m.w[v[3]]
        if _contains(a, b, c, point) or _contains(c, d, a, point):
            z = wp.vec2d()
            match = bool(False)
            for i in range(4):
                if point == m.w[v[i]]:
                    match = True
                    z = m.z[q, v[i]]
            if not match:
                z = _local_inverse(m, q, point)
            t = m.transform
            return div(mul(t[q, 3], z) - t[q, 1], t[q, 0] - mul(t[q, 2], z))
    return _nan()


@wp.kernel(enable_backward=False)
def _evaluate_kernel(
    m: CrDiskData,
    points: wp.array[wp.vec2d],
    operation: int,
    out: wp.array[wp.vec2d],
):
    i = wp.tid()
    if operation == 0:
        out[i] = crmap(m, points[i])
    elif operation == 1:
        out[i] = crinvmap(m, points[i])
    else:
        out[i] = crderiv(m, points[i])


class CrDiskMap:
    """Map the unit disk onto a finite polygon using cross ratios.

    Use at least four vertices in counterclockwise order. The constructor
    splits sharp corners, builds a constrained Delaunay triangulation and
    solves for one cross ratio per interior diagonal. Pass ``data`` to
    ``crmap``, ``crinvmap`` or ``crderiv`` inside Warp kernels.
    """

    def __init__(self, polygon, tol=1e-8, device=None):
        if polygon.is_inf or len(polygon) < 4:
            raise ValueError("CrDiskMap requires at least four finite vertices")
        if not 0 < tol < 1:
            raise ValueError("CrDiskMap tolerance must be between zero and one")
        self.device = wp.get_device(device) if device is not None else polygon.device
        device = self.device
        vertices, _, _ = scfix("d", polygon.vertex, polygon.angle - 1, device=device)
        if np.any(vertices == np.roll(vertices, 1)):
            raise ValueError("Consecutive vertices must be distinct")
        w, quads, self._triangles = _quadrilaterals(as_complex(vertices, device))
        self.polygon = Polygon(to_numpy(w), device=device)
        beta = self.polygon.angle - 1
        order = max(4, math.ceil(-math.log10(tol)))
        n = len(quads)
        m = CrDiskData()
        m.w = w
        m.beta = wp.array(beta, dtype=wp.float64, device=device)
        m.quads = quads
        m.qdat = scqdata(beta, order, device)
        m.z = wp.empty((n, n + 3), dtype=wp.vec2d, device=device)
        m.aff = wp.empty((n, 2), dtype=wp.vec2d, device=device)
        m.transform = wp.zeros((n, 4), dtype=wp.vec2d, device=device)
        s = _Parameters()
        s.data = m
        s.target = wp.empty(n, dtype=wp.vec2d, device=device)
        s.raw = wp.empty((n, 4), dtype=wp.vec2d, device=device)
        s.error = wp.empty(n, dtype=wp.float64, device=device)
        x = wp.empty(n, dtype=wp.float64, device=device)
        wp.launch(_initialize_kernel, n, [s, x], device=device)
        nesolve(_residual, s, x, tol=tol, maxiter=100 * n, digits=order, identity=True, step_tol=tol / 10)
        self._ratios = wp.empty_like(x)
        accuracy = wp.empty(1, dtype=wp.float64, device=device)
        q8 = m.qdat if order == 8 else scqdata(beta, 8, device)
        wp.launch(_finish_kernel, 1, [s, x, q8, self._ratios, accuracy], device=device)
        self._accuracy = float(accuracy.numpy()[0])
        if not math.isfinite(self._accuracy):
            raise ArithmeticError("Could not normalize the cross-ratio disk map")
        self.data = m

    @property
    def crossratio(self):
        """Return one positive prevertex cross ratio per interior diagonal."""
        return self._ratios.numpy()

    @property
    def affine(self):
        """Return each chart's complex scale and translation as two columns."""
        return to_numpy(self.data.aff)

    @property
    def qlgraph(self):
        """Return a zero-based quadrilateral graph with one column per diagonal."""
        return QGraph.from_triangles(self.data.quads.numpy(), self._triangles.numpy())

    @property
    def wcfix(self):
        """Return the one-based center chart number and four Möbius coefficients."""
        return np.concatenate(([1], to_numpy(self.data.transform)[0]))

    @property
    def qdata(self):
        """Return the matrix of Gauss–Jacobi nodes and weights."""
        return self.data.qdat.numpy()

    def accuracy(self):
        """Return the largest absolute discrepancy in the polygon cross ratios."""
        return self._accuracy

    def _device_query(self, points, operation):
        out = wp.empty_like(points)
        if points.size:
            wp.launch(_evaluate_kernel, points.size, [self.data, points, operation, out], device=self.device)
        return out

    def _evaluate(self, points, operation):
        out = self._device_query(as_complex(points, self.device), operation)
        return to_numpy(out).reshape(np.shape(points))

    def eval(self, zp):
        """Map points from the unit disk into the polygon."""
        return self._evaluate(zp, 0)

    def evalinv(self, wp):
        """Map polygon points back to the unit disk."""
        return self._evaluate(wp, 1)

    def evaldiff(self, zp):
        """Return the complex derivative at the supplied disk points."""
        return self._evaluate(zp, 2)
