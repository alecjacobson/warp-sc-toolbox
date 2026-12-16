"""Validated interpolation of the inverse disk map for dense point queries.

A table for an r by r grid costs 64(r+1)^2 + 8r^2 bytes plus two vectors.
Its size is independent of the number of queries and polygon vertices.
Use a new table whenever the solved parameters change.
"""

import operator

import warp as wp

from .canonical import DISK, DiskMap, MapData, derivative, inverse_from, inverse_map, second_derivative
from .core import EPS, C, D, div, mul


@wp.struct
class _Node:
    value: C
    dx: C
    dy: C
    dxy: C


@wp.struct
class DiskInverseData:
    """Store an immutable disk map, grid geometry and sampled cell errors."""

    mapping: MapData
    grid: wp.array[C]
    nodes: wp.array2d[_Node]
    errors: wp.array2d[D]


@wp.kernel(enable_backward=False)
def _validate_kernel(table: DiskInverseData, resolution: int, invalid: wp.array[int]):
    # The polygon is convex and counterclockwise iff every vertex lies
    # to the left of every oriented edge (allowing collinear vertices).
    i = wp.tid()
    w = table.mapping.w
    n = w.shape[0]
    m = table.mapping
    if not wp.isfinite(m.z[i]) or not wp.isfinite(m.beta[i]) or not wp.isfinite(m.c[0]) or m.c[0] == C():
        wp.atomic_max(invalid, 0, 2)
        return
    side = w[(i + 1) % n] - w[i]
    if not wp.isfinite(side) or wp.length_sq(side) == D(0):
        wp.atomic_max(invalid, 0, 1)
        return
    lo = C(w[0])
    hi = C(w[0])
    for j in range(n):
        offset = w[j] - w[i]
        area = side[0] * offset[1] - side[1] * offset[0]
        if area < -D(8) * EPS * wp.length(side) * wp.length(offset):
            wp.atomic_max(invalid, 0, 1)
            return
        if i == 0:
            lo = wp.min(lo, w[j])
            hi = wp.max(hi, w[j])
    if i == 0:
        step = (hi - lo) / D(resolution)
        if not wp.isfinite(step) or wp.min(step[0], step[1]) <= D(0):
            wp.atomic_max(invalid, 0, 1)
        table.grid[0] = lo
        table.grid[1] = step


@wp.func
def _grid_point(table: DiskInverseData, i: D, j: D):
    h = table.grid[1]
    return table.grid[0] + C(h[0] * i, h[1] * j)


@wp.kernel(enable_backward=False)
def _nodes_kernel(table: DiskInverseData):
    j, i = wp.tid()
    m = table.mapping
    p = _grid_point(table, D(i), D(j))
    node = _Node()
    node.value = C(D(wp.nan), D(wp.nan))
    table.nodes[j, i] = node
    # Only cells entirely within the polygon may be interpolated. Exclude
    # boundary nodes where an inverse derivative can vanish or diverge.
    for k in range(m.w.shape[0]):
        edge = m.w[(k + 1) % m.w.shape[0]] - m.w[k]
        offset = p - m.w[k]
        if edge[0] * offset[1] <= edge[1] * offset[0]:
            return
    z, ok = inverse_map(m, p)
    if not ok or wp.length_sq(z) >= D(1):
        return
    slope = div(C(D(1), D(0)), derivative(m, z))
    curvature = -mul(second_derivative(m, z), mul(mul(slope, slope), slope))
    if not wp.isfinite(slope) or not wp.isfinite(curvature):
        return
    # For g=f^{-1}, g'=1/f' and g''=-f''/(f')^3.
    # Analyticity gives g_y=i*g' and g_xy=i*g''. Scale to unit-cell coordinates.
    h = table.grid[1]
    node.value = z
    node.dx = slope * h[0]
    node.dy = C(-slope[1], slope[0]) * h[1]
    node.dxy = C(-curvature[1], curvature[0]) * (h[0] * h[1])
    table.nodes[j, i] = node


@wp.func
def _basis(t: D):
    # Cubic Hermite values and slopes at zero and one.
    s = D(1) - t
    return wp.vec4d((D(1) + D(2) * t) * s * s, (D(1) + D(2) * s) * t * t, t * s * s, -s * t * t)


@wp.func
def _hermite(table: DiskInverseData, i: int, j: int, x: wp.vec4d, y: wp.vec4d):
    result = C()
    for row in range(2):
        for col in range(2):
            node = table.nodes[j + row, i + col]
            result += y[row] * (x[col] * node.value + x[col + 2] * node.dx)
            result += y[row + 2] * (x[col] * node.dy + x[col + 2] * node.dxy)
    return result


@wp.func
def _interpolate(table: DiskInverseData, i: int, j: int, u: D, v: D):
    return _hermite(table, i, j, _basis(u), _basis(v))


@wp.kernel(enable_backward=False)
def _errors_kernel(table: DiskInverseData):
    j, i = wp.tid()
    table.errors[j, i] = D(wp.inf)
    error = D(0)
    # The center alone can be misleading for harmonic functions. Also
    # probe the four edge midpoints, which are independent of node data.
    for k in range(5):
        u = D(0.5)
        v = D(0.5)
        if k < 2:
            u = D(k)
        elif k < 4:
            v = D(k - 2)
        estimate = _interpolate(table, i, j, u, v)
        if not wp.isfinite(estimate) or wp.length_sq(estimate) >= D(1):
            return
        point = _grid_point(table, D(i) + u, D(j) + v)
        refined, ok = inverse_from(table.mapping, point, estimate)
        if not ok or not wp.isfinite(refined):
            return
        error = wp.max(error, wp.length(refined - estimate))
    table.errors[j, i] = error


@wp.func
def lookup_inverse(table: DiskInverseData, point: C, tolerance: D):
    """Approximate a polygon point's preimage by bicubic Hermite interpolation.

    Return the estimate, the cell's maximum sampled absolute error in disk
    coordinates, and acceptance. This error compares five probes to Newton
    refinement. It is not a bound at arbitrary points. A cell is rejected
    if any probe failed or exceeded the requested tolerance. Rejection
    returns a NaN estimate and False. Use refine_inverse for a Newton solve.
    """
    nan = C(D(wp.nan), D(wp.nan))
    step = table.grid[1]
    offset = point - table.grid[0]
    u = offset[0] / step[0]
    v = offset[1] / step[1]
    n = table.errors.shape[0]
    if not (u >= D(0) and v >= D(0) and u < D(n) and v < D(n)):
        return nan, D(wp.inf), False
    i = int(u)
    j = int(v)
    error = table.errors[j, i]
    if not wp.isfinite(error) or not (error <= tolerance):
        return nan, error, False
    z = _interpolate(table, i, j, u - D(i), v - D(j))
    if not wp.isfinite(z) or wp.length_sq(z) >= D(1):
        return nan, D(wp.inf), False
    return z, error, True


@wp.func(inline=False)
def refine_inverse(table: DiskInverseData, point: C):
    """Solve for a disk preimage using the table for initialization.

    Return the refined point and convergence flag at the original map's
    precision. Any usable cell can seed Newton, even if lookup_inverse
    rejected its sampled error at a requested tolerance. Use the full
    inverse solver when interpolation is unavailable or Newton fails.
    Never return an unrefined estimate.
    """
    seed, _error, valid = lookup_inverse(table, point, D(wp.inf))
    if valid:
        z, ok = inverse_from(table.mapping, point, seed)
        if ok:
            return z, True
    return inverse_map(table.mapping, point)


class DiskInverseTable:
    """Build an optional inverse lookup table for a bounded convex polygon.

    For nonconvex targets use inverse_map directly. Construct the table
    outside CUDA graph capture and rebuild it whenever the map changes.

    Args:
        mapping: A solved DiskMap or disk MapData whose parameters will
            remain unchanged for the lifetime of the table.
        resolution: Number of cells along each axis of the bounding box.
            A larger grid samples points closer to the boundary.

    Construction checks convexity, solves at interior grid nodes and tests
    each complete cell at its center and four edge midpoints. Pass ``data``
    to lookup_inverse or refine_inverse in a Warp kernel. The construction
    reads one status flag back to the host. Querying needs no host transfers.
    """

    def __init__(self, mapping, resolution=64):
        m = mapping.data if isinstance(mapping, DiskMap) else mapping
        if getattr(m, "_cls", None) is not MapData:
            raise TypeError("Expected a solved DiskMap or MapData")
        if m.kind != DISK:
            raise ValueError("Inverse lookup is only defined for disk maps")
        n = operator.index(resolution)
        if n < 3 or (n + 1) ** 2 >= 2**31:
            raise ValueError("Expected at least three cells per axis and fewer than 2^31 grid nodes")
        if m.w is None or len(m.w) < 3:
            raise ValueError("Expected a solved map with at least three vertices")
        device = m.w.device
        if (
            any(arr is None or arr.device != device for arr in (m.z, m.beta, m.c, m.q))
            or m.w.ndim != 1
            or m.z.shape != m.w.shape
            or m.beta.shape != m.w.shape
            or m.c.shape != (1,)
            or m.q.ndim != 2
            or m.q.shape[0] == 0
            or m.q.shape[1] != 2 * (len(m.w) + 1)
            or not 0 < m.tol < 1
        ):
            raise ValueError("Expected compatible disk parameters and quadrature data on a single device")
        table = DiskInverseData()
        table.mapping = m
        table.grid = wp.empty(2, dtype=C, device=device)
        invalid = wp.zeros(1, dtype=int, device=device)
        wp.launch(_validate_kernel, len(m.w), [table, n, invalid], device=device)
        status = invalid.numpy()[0]
        if status == 2:
            raise ValueError("Expected finite solved disk parameters and a nonzero map constant")
        if status:
            raise ValueError("Inverse lookup requires a bounded convex polygon in counterclockwise order")
        table.nodes = wp.empty((n + 1, n + 1), dtype=_Node, device=device)
        table.errors = wp.empty((n, n), dtype=D, device=device)
        wp.launch(_nodes_kernel, table.nodes.shape, [table], device=device)
        wp.launch(_errors_kernel, table.errors.shape, [table], device=device)
        self.data = table
