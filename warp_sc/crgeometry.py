"""Construct the quadrilateral graph used by the cross-ratio formulation.

Each diagonal represents one quadrilateral. The first and third components
of its vertex tuple are that diagonal, the second and fourth the opposing
vertices in clockwise order. Two quadrilaterals sharing a triangle have
three common vertices. All internal indices are zero-based.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp


@dataclass(frozen=True)
class QGraph:
    """Represent the zero-based C++ quadrilateral graph in NumPy column order."""

    edge: np.ndarray
    qlvert: np.ndarray
    qledge: np.ndarray
    adjacent: np.ndarray

    @classmethod
    def from_triangles(cls, quads, triangles):
        """Expand the compact triangulation only when the host requests it."""
        count = len(quads)
        n = count + 3
        boundary = np.arange(n, dtype=np.int32)
        edge = np.hstack((quads[:, [0, 2]].T, [boundary, (boundary + 1) % n]))
        ids = {tuple(sorted(pair)): i for i, pair in enumerate(edge.T)}
        # Each pair of side edges follows its incident triangle in
        # counterclockwise order. Emit the earlier triangle first.
        opposite = {}
        for a, b, c in triangles:
            for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
                opposite.setdefault(ids[tuple(sorted((x, y)))], z)
        qledge = np.empty((4, count), dtype=np.int32)
        adjacent = np.zeros((count, count), dtype=np.int32)
        for i, (a, b, c, d) in enumerate(quads):
            sides = [(c, b), (b, a), (a, d), (d, c)]
            if opposite[i] == d:
                sides = sides[2:] + sides[:2]
            for j, pair in enumerate(sides):
                k = ids[tuple(sorted(pair))]
                qledge[j, i] = k
                if k < count:
                    adjacent[i, k] = 1
        return cls(edge, quads.T, qledge, adjacent)


@wp.func
def _area(a: wp.vec2d, b: wp.vec2d) -> wp.float64:
    return a[0] * b[1] - a[1] * b[0]


@wp.func
def _angle(a: wp.vec2d, b: wp.vec2d) -> wp.float64:
    return wp.atan2(_area(a, b), wp.dot(a, b))


@wp.func
def _positive_angle(a: wp.vec2d, b: wp.vec2d) -> wp.float64:
    angle = _angle(a, b)
    if angle < wp.float64(0):
        angle += wp.float64(6.283185307179586)
    return angle


@wp.func
def _sharp(a: wp.vec2d, b: wp.vec2d, c: wp.vec2d) -> bool:
    return _angle(b - a, c - b) > wp.float64(2.356194490192345)


@wp.func
def _split_corners(vertices: wp.array[wp.vec2d], out: wp.array[wp.vec2d]):
    # Insert one extra point on each incident side of an acute corner.
    n = vertices.shape[0]
    size = int(0)
    for i in range(n):
        a = vertices[(i + n - 1) % n]
        b = vertices[i]
        c = vertices[(i + 1) % n]
        if _sharp(a, b, c):
            distance = wp.min(wp.length(c - b), wp.length(a - b))
            for j in range(n):
                p = vertices[j] - b
                if _area(c - b, p) > wp.float64(0) and _area(p, a - b) > wp.float64(0):
                    distance = wp.min(distance, wp.length(p))
            half = wp.float64(0.5) * distance
            out[size] = b + half * wp.normalize(a - b)
            out[size + 1] = b
            out[size + 2] = b + half * wp.normalize(c - b)
            size += 3
        else:
            out[size] = b
            size += 1
    return size


@wp.kernel(enable_backward=False)
def _split_kernel(
    vertices: wp.array[wp.vec2d],
    out: wp.array[wp.vec2d],
    count: wp.array[int],
):
    count[0] = _split_corners(vertices, out)


@wp.func
def _subdivide(
    w: wp.array[wp.vec2d],
    ids: wp.array[int],
    n: int,
) -> wp.vec2i:
    # Try the smallest interior angle first. If another vertex lies in
    # this ear, connect to a visible interior vertex instead.
    j = int(0)
    best = wp.float64(-4)
    for i in range(n):
        a = w[ids[(i + n - 1) % n]]
        b = w[ids[i]]
        c = w[ids[(i + 1) % n]]
        angle = _angle(b - a, c - b)
        if angle > best:
            best = angle
            j = i

    left = (j + n - 1) % n
    right = (j + 1) % n
    u = w[ids[left]]
    v = w[ids[j]]
    t = w[ids[right]]
    tangent = wp.normalize(v - u) + wp.normalize(t - v)
    nearest = wp.float64(1e300)
    chosen = int(-1)
    for k in range(n):
        if k == left or k == j or k == right:
            continue
        point = w[ids[k]]
        if _area(v - u, point - u) < wp.float64(0) or _area(t - v, point - v) < wp.float64(0):
            continue
        if _area(u - t, point - t) < wp.float64(0):
            continue
        prev = w[ids[(k + n - 1) % n]]
        following = w[ids[(k + 1) % n]]
        if _positive_angle(following - point, v - point) >= _positive_angle(following - point, prev - point):
            continue
        distance = wp.abs(_area(tangent, point - v))
        if distance < nearest:
            nearest = distance
            chosen = k
    if chosen >= 0:
        return wp.vec2i(wp.min(j, chosen), wp.max(j, chosen))
    return wp.vec2i(wp.min(left, right), wp.max(left, right))


@wp.func
def _triangulate(
    w: wp.array[wp.vec2d],
    stack: wp.array[int],
    ids: wp.array[int],
    triangles: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
) -> bool:
    # The stack stores each sub-polygon followed by its size. Splitting
    # adds two duplicate endpoints and one count (at most n-3 splits).
    n = w.shape[0]
    for i in range(n):
        stack[i] = i
    stack[n] = n
    top = int(n + 1)
    diagonal = int(0)
    triangle = int(0)
    while top > 0:
        size = stack[top - 1]
        top -= size + 1
        if size == 3:
            triangles[triangle] = wp.vec3i(stack[top], stack[top + 1], stack[top + 2])
            triangle += 1
            continue
        for i in range(size):
            ids[i] = stack[top + i]
        pair = _subdivide(w, ids, size)
        start = pair[0]
        end = pair[1]
        if end - start < 2 or end - start > size - 2:
            return False
        a = ids[start]
        b = ids[end]
        edges[diagonal] = wp.vec2i(wp.min(a, b), wp.max(a, b))
        diagonal += 1
        for i in range(start, end + 1):
            stack[top] = ids[i]
            top += 1
        stack[top] = end - start + 1
        top += 1
        for i in range(end, size + start + 1):
            stack[top] = ids[i % size]
            top += 1
        stack[top] = size - end + start + 1
        top += 1
    return True


@wp.func
def _opposite(triangle: wp.vec3i, a: int, b: int) -> int:
    hits = int(0)
    other = int(-1)
    for k in range(3):
        if triangle[k] == a or triangle[k] == b:
            hits += 1
        else:
            other = triangle[k]
    if hits == 2:
        return other
    return -1


@wp.func
def _delaunay(
    w: wp.array[wp.vec2d],
    triangles: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    quads: wp.array[wp.vec4i],
) -> bool:
    # The C++ implementation tracks triangle-edge incidence explicitly.
    # Recover it by scanning triangles here, keeping the workspace linear.
    n = w.shape[0]
    for sweep in range(n * n):
        changed = bool(False)
        for e in range(n - 3):
            a = edges[e][0]
            c = edges[e][1]
            b = int(-1)
            d = int(-1)
            first = int(-1)
            second = int(-1)
            for i in range(n - 2):
                vertex = _opposite(triangles[i], a, c)
                if vertex != -1:
                    if first == -1:
                        first = i
                        b = vertex
                    else:
                        second = i
                        d = vertex
                        break
            if second < 0:
                return False
            ac = w[c] - w[a]
            # Flip if the sum of opposing angles exceeds pi. Avoid
            # oscillation on cyclic quadrilaterals.
            total = wp.abs(_angle(w[b] - w[a], ac)) + wp.abs(_angle(ac, w[d] - w[a]))
            total += wp.abs(_angle(w[b] - w[c], -ac)) + wp.abs(_angle(-ac, w[d] - w[c]))
            if total < wp.float64(3.14159265358979):
                edges[e] = wp.vec2i(b, d)
                triangles[first] = wp.vec3i(a, b, d)
                triangles[second] = wp.vec3i(c, b, d)
                changed = True
            elif _area(ac, w[b] - w[a]) > wp.float64(0):
                quads[e] = wp.vec4i(a, b, c, d)
            else:
                quads[e] = wp.vec4i(a, d, c, b)
        if not changed:
            return True
    return False


@wp.func
def _narrow_channel(w: wp.array[wp.vec2d], edges: wp.array[wp.vec2i]) -> bool:
    # Inspect only the neighbors connected to each endpoint in the CDT.
    n = w.shape[0]
    for i in range(n):
        j = (i + 1) % n
        a = w[i]
        b = w[j]
        if _sharp(w[(i + n - 1) % n], a, b) or _sharp(a, b, w[(j + 1) % n]):
            continue
        side = b - a
        threshold = wp.length_sq(side) / wp.float64(18)
        for e in range(2 * n - 3):
            pair = wp.vec2i(e % n, (e + 1) % n)
            if e >= n:
                pair = edges[e - n]
            for k in range(2):
                endpoint = pair[k]
                other = pair[1 - k]
                if (endpoint == i or endpoint == j) and other != i and other != j:
                    p = w[other]
                    nearest = w[endpoint]
                    if _area(side, p - a) > wp.float64(0):
                        projection = wp.dot(side, p - a) / wp.length_sq(side)
                        nearest = a + wp.clamp(projection, wp.float64(0), wp.float64(1)) * side
                    if wp.length_sq(p - nearest) < threshold:
                        return True
    return False


@wp.kernel(enable_backward=False)
def _graph_kernel(
    w: wp.array[wp.vec2d],
    stack: wp.array[int],
    ids: wp.array[int],
    triangles: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    quads: wp.array[wp.vec4i],
    status: wp.array[int],
):
    if not _triangulate(w, stack, ids, triangles, edges):
        status[0] = 1
        return
    if not _delaunay(w, triangles, edges, quads):
        status[0] = 2
        return
    if _narrow_channel(w, edges):
        status[0] = 3
        return
    status[0] = 0


def _quadrilaterals(w):
    """Return split vertices, one clockwise vertex tuple per diagonal and the triangles."""
    device = w.device
    count = wp.empty(1, dtype=int, device=device)
    split = wp.empty(3 * len(w), dtype=wp.vec2d, device=device)
    wp.launch(_split_kernel, 1, [w, split, count], device=device)
    n = int(count.numpy()[0])
    vertices = split[:n]
    quads = wp.empty(n - 3, dtype=wp.vec4i, device=device)
    triangles = wp.empty(n - 2, dtype=wp.vec3i, device=device)
    wp.launch(
        _graph_kernel,
        1,
        [
            vertices,
            wp.empty(4 * n, dtype=int, device=device),
            wp.empty(n, dtype=int, device=device),
            triangles,
            wp.empty(n - 3, dtype=wp.vec2i, device=device),
            quads,
            count,
        ],
        device=device,
    )
    status = int(count.numpy()[0])
    if status == 3:
        raise NotImplementedError("CrDiskMap requires narrow-channel edge splitting for this polygon")
    if status:
        raise ValueError("Could not triangulate the polygon for CrDiskMap")
    return vertices, quads, triangles
