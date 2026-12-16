"""Complex arithmetic, polygon geometry and Gauss–Jacobi rules."""

import math

import numpy as np
import warp as wp

D = wp.float64
C = wp.vec2d
PI = wp.constant(D(math.pi))
EPS = wp.constant(D(2.220446049250313e-16))


@wp.func
def mul(a: C, b: C):
    return C(a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


@wp.func
def conj(a: C):
    return C(a[0], -a[1])


@wp.func
def div(a: C, b: C):
    return mul(a, conj(b)) / wp.dot(b, b)


@wp.func
def cis(t: D):
    return C(wp.cos(t), wp.sin(t))


@wp.func
def clog(a: C):
    return C(wp.log(wp.length(a)), wp.atan2(a[1], a[0]))


@wp.func
def cexp(a: C):
    return wp.exp(a[0]) * cis(a[1])


@wp.func
def cpow(a: C, b: D):
    return cexp(b * clog(a))


@wp.func
def csqrt(a: C):
    r = wp.sqrt((wp.length(a) + wp.abs(a[0])) * D(0.5))
    if r == D(0.0):
        return C()
    if a[0] >= D(0.0):
        return C(r, a[1] / (D(2.0) * r))
    return C(wp.abs(a[1]) / (D(2.0) * r), wp.where(a[1] < D(0.0), -r, r))


def as_complex(values, device=None):
    """Upload complex points as a flat array of real/imaginary pairs."""
    data = np.ascontiguousarray(values, dtype=np.complex128).reshape(-1)
    return wp.array(data.view(np.float64).reshape(-1, 2), dtype=C, device=device)


def to_numpy(values):
    """Read a vec2d array into a complex NumPy array with the same logical shape."""
    return values.numpy().view(np.complex128).reshape(values.shape)


@wp.func
def turning_angle(w: wp.array[C], i: int):
    n = w.shape[0]
    a = w[i] - w[(i + n - 1) % n]
    b = w[(i + 1) % n] - w[i]
    if not wp.isfinite(a) or not wp.isfinite(b):
        return D(wp.nan)
    p = mul(a, conj(b))
    beta = wp.atan2(p[1], p[0]) / PI
    return wp.where(wp.abs(beta + D(1.0)) < D(1.0e-12), D(1.0), beta)


@wp.kernel
def _angles(w: wp.array[C], out: wp.array[D]):
    i = wp.tid()
    out[i] = turning_angle(w, i)


def scangle(w, device=None):
    """Return signed turning exponents, in units of pi."""
    v = as_complex(w, device)
    beta = wp.empty(v.shape, dtype=D, device=v.device)
    wp.launch(_angles, v.size, inputs=[v, beta], device=v.device)
    return beta.numpy()


@wp.func
def inside(z: C, w: wp.array[C], beta: wp.array[D], tol: D):
    n = w.shape[0]
    scale = D(0.0)
    for i in range(n):
        scale += wp.length(w[(i + 1) % n] - w[i])
    scale /= D(n)
    if scale <= EPS:
        return False
    angle_sum = D(0.0)
    boundary = D(0.0)
    on_edge = bool(False)
    for i in range(n):
        j = (i + 1) % n
        a = w[i] / scale - z / scale
        b = w[j] / scale - z / scale
        if wp.length(a) < EPS:
            a = C(EPS, D(0.0))
        if wp.length(b) < EPS:
            b = C(EPS, D(0.0))
        p = div(b, a)
        angle = wp.atan2(p[1], p[0]) / PI
        tangent = w[j] - w[i]
        if wp.length(tangent) == D(0.0):
            for k in range(2, n):
                tangent = w[(i + k) % n] - w[i]
                if wp.length(tangent) > D(0.0):
                    break
        rotated = mul(a, conj(wp.normalize(tangent)))
        at_vertex = wp.length(a) < tol
        if at_vertex:
            boundary -= D(1.0) + beta[i]
        if wp.abs(rotated[1]) < D(10.0) * tol and (wp.abs(angle) > D(0.9) or at_vertex or wp.length(b) < tol):
            on_edge = True
            boundary += D(1.0)
        else:
            angle_sum += angle
    if on_edge:
        return wp.round(wp.abs(angle_sum) + boundary) != D(0.0) and angle_sum != D(0.0)
    return wp.round(angle_sum * D(0.5)) != D(0.0)


@wp.kernel
def _inside(z: wp.array[C], w: wp.array[C], beta: wp.array[D], tol: D, out: wp.array[bool]):
    i = wp.tid()
    out[i] = inside(z[i], w, beta, tol)


def isinpoly(z, w, beta=None, tol=np.finfo(float).eps, device=None):
    """Classify points by winding number using the toolbox boundary convention."""
    points, vertices = as_complex(z, device), as_complex(w, device)
    if beta is None:
        b = wp.empty(vertices.size, dtype=D, device=device)
        wp.launch(_angles, vertices.size, inputs=[vertices, b], device=device)
    else:
        b = wp.array(beta, dtype=D, device=device)
        if b.shape != vertices.shape:
            raise ValueError("Expected one exponent per vertex")
    out = wp.empty(points.size, dtype=bool, device=device)
    wp.launch(_inside, points.size, inputs=[points, vertices, b, tol, out], device=device)
    return out.numpy()


def _binding_argument(value, alias, name, alias_name, *, required=True):
    """Resolve a C++ binding keyword and its original Warp spelling."""
    if value is None:
        if alias is None and required:
            raise TypeError(f"Missing required argument {name!r}")
        return alias
    if alias is not None:
        raise TypeError(f"Pass just one of {name!r} and {alias_name!r}")
    return value


class Polygon:
    """Store counterclockwise vertices and interior angles divided by pi."""

    def __init__(self, vertices=None, angles=None, device=None, *, vertex=None, angle=None):
        vertex = _binding_argument(vertices, vertex, "vertices", "vertex")
        angle = _binding_argument(angles, angle, "angles", "angle", required=False)
        self.device = wp.get_device(device)
        v = np.asarray(vertex, dtype=np.complex128).reshape(-1)
        eps = np.finfo(float).eps
        if v.size > 1 and abs(v[0] - v[-1]) < 3 * eps:
            v = v[:-1]
        if np.isnan(v).any():
            raise ValueError("Polygon vertices cannot be NaN")
        self.is_inf = bool(np.isinf(v).any())
        if angle is None or np.size(angle) == 0:
            if self.is_inf:
                raise ValueError("An unbounded polygon requires explicit angles")
            a = scangle(v, self.device) + 1
            slit = np.abs(a - 2) < 100 * eps
            if slit.any():
                a[slit] = 2.0 * isinpoly(v[slit], v[~slit], device=self.device) if not slit.all() else 0
        else:
            a = np.asarray(angle, dtype=float).reshape(-1)
            if v.size != a.size or not np.isfinite(a).all():
                raise ValueError("Provide one finite angle per vertex")
        index = (a - 1).sum() / 2
        if abs(index - round(index)) > 100 * math.sqrt(v.size) * eps:
            raise ValueError("Invalid polygon angle sum")
        if index >= 0 and np.any(a):
            v, a = v[::-1], 2 - a[::-1]
        self.vertex = v.copy()
        self.angle = a.copy()

    def __len__(self):
        return len(self.vertex)

    @property
    def length(self):
        """Return the number of stored vertices after removing any repeated closing point."""
        return len(self)


@wp.func(inline=False)
def jacobi_column(j: int, alpha: D, beta: wp.array[D], mass: D, q: wp.array2d[D], e: wp.array2d[D]):
    # Golub–Welsch. Implicit QL on the tridiagonal Jacobi matrix needs
    # only the first eigenvector row. Each thread owns one quadrature rule.
    n = q.shape[0]
    w = j + e.shape[1]
    b = D(0.0)
    if j < beta.shape[0]:
        b = beta[j]
    if not (b > D(-1.0)):
        return
    ab = alpha + b
    one = D(1.0)
    two = D(2.0)
    q[0, j] = (b - alpha) / (ab + two)
    q[0, w] = one
    e[0, j] = two * wp.sqrt((one + alpha) * (one + b) / (ab + D(3.0))) / (ab + two)
    for i in range(1, n):
        q[i,w] = D(0.0)
        k = D(i)
        t = ab + two * k
        q[i, j] = ab * (b - alpha) / (t * (t + two))
        k += one
        t += two
        e[i, j] = two * wp.sqrt(k * (k + alpha) * (k + b) * (k + ab) / (t * t - one)) / t
    e[n - 1, j] = D(0.0)
    for left in range(n):
        for iteration in range(64):
            m = int(left)
            while m < n - 1:
                if wp.abs(e[m, j]) <= EPS * (wp.abs(q[m, j]) + wp.abs(q[m + 1, j])):
                    break
                m += 1
            if m == left:
                break
            if iteration == 63:
                q[left, j] = D(wp.nan)
                return
            g = (q[left + 1, j] - q[left, j]) / (two * e[left, j])
            r = wp.sqrt(g * g + one)
            g = q[m, j] - q[left, j] + e[left, j] / (g + wp.where(g < D(0.0), -r, r))
            s = D(1.0)
            c = D(1.0)
            p = D(0.0)
            for i in range(m - 1, left - 1, -1):
                f = s * e[i, j]
                h = c * e[i, j]
                r = wp.sqrt(f * f + g * g)
                if wp.abs(f) >= wp.abs(g):
                    if f < D(0.0):
                        r = -r
                elif g < D(0.0):
                    r = -r
                e[i + 1, j] = r
                s = f / r
                c = g / r
                g = q[i + 1, j] - p
                r = (q[i, j] - g) * s + two * c * h
                p = s * r
                q[i + 1, j] = g + p
                g = c * r - h
                f = q[i + 1, w]
                q[i + 1, w] = s * q[i, w] + c * f
                q[i, w] = c * q[i, w] - s * f
            q[left, j] -= p
            e[left, j] = g
            e[m, j] = D(0.0)
    factor = mass
    if alpha == D(0.0):
        factor = wp.pow(two, b + one) / (b + one)
    for i in range(n):
        least = int(i)
        for idx in range(i + 1, n):
            if q[idx, j] < q[least, j]:
                least = idx
        node = q[least, j]
        weight = q[least, w]
        q[least, j] = q[i, j]
        q[least, w] = q[i, w]
        q[i, j] = node
        q[i, w] = factor * weight * weight


@wp.kernel(enable_backward=False)
def _gauss_jacobi(alpha: D, beta: wp.array[D], mass: D, q: wp.array2d[D], e: wp.array2d[D]):
    jacobi_column(wp.tid(), alpha, beta, mass, q, e)


def scqdata(beta, nqpts, device=None):
    """Compute the node and weight columns for all corners and one regular interval."""
    if nqpts < 1:
        raise ValueError("Quadrature order must be positive")
    b = wp.array(np.asarray(beta, dtype=float).reshape(-1), dtype=D, device=device)
    q = wp.zeros((nqpts, 2 * (b.size + 1)), dtype=D, device=device)
    work = wp.empty((nqpts, b.size + 1), dtype=D, device=device)
    wp.launch(_gauss_jacobi, b.size + 1, inputs=[0.0, b, 0.0, q, work], device=device)
    return q


def gaussj(n, alf=0.0, bet=0.0, device=None):
    """Return ascending Gauss–Jacobi nodes and weights for (1-x)^alf (1+x)^bet."""
    if n < 1 or min(alf, bet) <= -1:
        raise ValueError("Require n >= 1 and both exponents > -1")
    mass = 2 ** (alf + bet + 1) * math.gamma(alf + 1) * math.gamma(bet + 1) / math.gamma(alf + bet + 2)
    q = wp.zeros((n, 2), dtype=D, device=device)
    work = wp.empty((n, 1), dtype=D, device=device)
    wp.launch(_gauss_jacobi, 1, inputs=[alf, wp.array([bet], dtype=D, device=device), mass, q, work], device=device)
    return tuple(q.numpy().T)
