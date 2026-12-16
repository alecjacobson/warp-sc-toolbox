"""Reuse the smooth part of the logarithmic derivative along a disk edge."""

import warp as wp

from .batch_node import node
from .canonical import MapData, _arg
from .core import C, D, cis, div, mul

# Leave the nearest vertices on each side of the arc in the direct sum.
_NEIGHBORS = wp.constant(20)
# A full group has room for 12 coefficients, base, weight and radius
# in the side-length scratch array before the edge update overwrites it.
GROUP = wp.constant(16)
GROUP_THRESHOLD = wp.constant(2048)
_MARGIN = wp.constant(320)
_DEGREE = wp.constant(12)
_Moments = wp.types.vector(length=12, dtype=D)


@wp.func
def _expansion_radius(m: MapData, i: int, j: int, mid: C):
    """Return the largest tangent of a half-angle on this arc, or zero for direct evaluation."""
    n = m.z.shape[0]
    if n <= 2 * _NEIGHBORS:
        return D(0)
    a = m.z[i]
    b = m.z[j]
    left = wp.length_sq(mid - a)
    right = wp.length_sq(mid - b)
    # Retain the adaptive subdivision test from tile_node on both halves.
    if D(4) * wp.length_sq(a - m.z[(i + n - 1) % n]) < left:
        return D(0)
    if D(4) * wp.length_sq(b - m.z[(j + 1) % n]) < right:
        return D(0)
    width = wp.max(left, right)
    if width <= D(0) or width >= D(1):
        return D(0)
    # Chord distance from the midpoint increases to the antipode, then
    # decreases. The closest vertex of the retained far arc is at an end.
    first = m.z[(j + _NEIGHBORS) % n]
    last = m.z[(i + n - _NEIGHBORS) % n]
    distance = wp.min(wp.length_sq(mid - first), wp.length_sq(mid - last))
    radius2 = width / (D(4) - width)
    if distance < D(4096) * radius2:
        return D(0)
    return wp.sqrt(radius2)


@wp.func
def _moments(m: MapData, mid: C, radius: D, start: int, count: int, skip: int, lane: int, size: int):
    # For a quadrature point at angle delta from mid and source b at
    # angle phi from mid, its log distance to b is
    # log|mid-b| + log cos(delta/2) + log(1 - cot(phi/2) tan(delta/2)).
    # The distance test bounds |cot(phi/2) * radius| by 1/32. Summing
    # the first 12 powers once shares the last log across both half-arcs.
    n = m.z.shape[0]
    base = D(0)
    exponent = D(0)
    sums = _Moments()
    # Visit count sources in circular order from start. A group-local
    # expansion skips the direct neighborhood inside this interval.
    for t in range(lane, count, size):
        k = start + t + wp.where(t >= skip, 2 * _NEIGHBORS, 0)
        if k >= n:
            k -= n
        diff = m.z[k] - mid
        length2 = wp.length_sq(diff)
        beta = m.beta[k]
        base += beta * wp.log(length2)
        exponent += beta
        scaled = D(2) * radius * (mid[0] * diff[1] - mid[1] * diff[0]) / length2
        term = beta
        for p in range(_DEGREE):
            term *= scaled
            sums[p] += term
    if size > 1:
        base = wp.tile_sum(wp.tile(base))[0]
        exponent = wp.tile_sum(wp.tile(exponent))[0]
        for p in range(_DEGREE):
            sums[p] = wp.tile_sum(wp.tile(sums[p]))[0]
    coefficients = _Moments()
    for p in range(_DEGREE):
        coefficients[p] = -sums[p] / D(p + 1)
    return D(0.5) * base, exponent, coefficients


@wp.func
def group_moments(m: MapData, start: int, lane: int, size: int, groups: wp.array[D]):
    """Share a distant-source expansion across a contiguous group of edges."""
    n = m.z.shape[0]
    center = start + GROUP // 2
    mid = m.z[center]
    width = wp.max(wp.length_sq(mid - m.z[start]), wp.length_sq(mid - m.z[(start + GROUP) % n]))
    first = (center + _MARGIN) % n
    last = (center + n - _MARGIN) % n
    distance = wp.min(wp.length_sq(mid - m.z[first]), wp.length_sq(mid - m.z[last]))
    if width <= D(0) or width >= D(1) or distance * (D(4) - width) < D(4096) * width:
        if lane == 0:
            groups[start] = D(0)
        return
    radius = wp.sqrt(width / (D(4) - width))
    count = n - 2 * _MARGIN + 1
    base, weight, coefficients = _moments(m, mid, radius, first, count, count, lane, size)
    if lane == 0:
        groups[start] = radius
        groups[start + 1] = base
        groups[start + 2] = weight
        for p in range(_DEGREE):
            groups[start + 3 + p] = coefficients[p]


@wp.func
def tile_group_moments(m: MapData, start: int, lane: int, groups: wp.array[D]):
    """Build moments for one group with the entire tile."""
    group_moments(m, start, lane, wp.block_dim(), groups)


@wp.func
def _group_log(m: MapData, group: int, groups: wp.array[D], point: C):
    center = m.z[group + GROUP // 2]
    denom = D(1) + wp.dot(center, point)
    x = (center[0] * point[1] - center[1] * point[0]) / (groups[group] * denom)
    value = D(0)
    for p in range(_DEGREE):
        value = x * (value + groups[group + 3 + _DEGREE - p - 1])
    return groups[group + 1] + D(0.5) * groups[group + 2] * wp.log(D(0.5) * denom) + value


@wp.func
def _expanded_node(
    m: MapData,
    start: int,
    index: int,
    mid: C,
    q: int,
    radius: D,
    base: D,
    weight: D,
    coefficients: _Moments,
    group: int,
    groups: wp.array[D],
):
    n = m.z.shape[0]
    a = m.z[index]
    half = D(0.5) * _arg(div(mid, a))
    offset = half * (D(1) + m.q[q, index])
    delta = D(0.5) * offset - half
    cosine = wp.cos(delta)
    x = wp.sin(delta) / (cosine * radius)
    value = D(0)
    for p in range(_DEGREE):
        value = x * (value + coefficients[_DEGREE - p - 1])
    log_sum = base + weight * wp.log(cosine) + value
    point = mul(a, cis(offset))
    if group >= 0:
        log_sum += _group_log(m, group, groups, point)
    nearby = D(0)
    for t in range(start, start + 2 * _NEIGHBORS):
        k = wp.where(t >= n, t - n, t)
        if k != index:
            nearby += m.beta[k] * wp.log(wp.length_sq(point - m.z[k]))
    sinc = D(2) * wp.sin(D(0.5) * offset) / offset
    factor = wp.abs(half) * wp.pow(wp.abs(half) * sinc, m.beta[index])
    return factor * wp.exp(log_sum + D(0.5) * nearby) * m.q[q, index + n + 1]


@wp.func
def edge_nodes(m: MapData, i: int, j: int, mid: C, lane: int, size: int, out: wp.array2d[D], groups: wp.array[D]):
    """Write paired quadrature contributions for one edge and report use of the expansion."""
    radius = _expansion_radius(m, i, j, mid)
    order = m.q.shape[0]
    if radius == D(0):
        for q in range(order):
            value = node(m, i, j, mid, q, lane, size) + node(m, j, i, mid, q, lane, size)
            if lane == 0:
                out[q, i] = value
        return False
    n = m.z.shape[0]
    group = wp.int32(-1)
    block = (i // GROUP) * GROUP
    if n >= GROUP_THRESHOLD and block + GROUP <= n:
        group = wp.where(groups[block] > D(0), block, -1)
    start = (j + n - _NEIGHBORS) % n
    first = (j + _NEIGHBORS) % n
    count = n - 2 * _NEIGHBORS
    skip = count
    if group >= 0:
        # Only the vertices interior to the group margin remain. Exclude
        # the 2 * _NEIGHBORS direct terms surrounding this particular edge.
        first = (group + GROUP // 2 + n - _MARGIN + 1) % n
        count = 2 * _MARGIN - 1 - 2 * _NEIGHBORS
        skip = (start + n - first) % n
    base, weight, coefficients = _moments(m, mid, radius, first, count, skip, lane, size)
    # Pair adjacent lanes so both ends of each half-arc run concurrently.
    if size == 1:
        for q in range(order):
            left = _expanded_node(m, start, i, mid, q, radius, base, weight, coefficients, group, groups)
            right = _expanded_node(m, start, j, mid, q, radius, base, weight, coefficients, group, groups)
            out[q, i] = left + right
    else:
        index = wp.where(lane % 2 == 0, i, j)
        for offset in range(0, order, size // 2):
            q = offset + lane // 2
            value = D(0)
            if q < order:
                value = _expanded_node(m, start, index, mid, q, radius, base, weight, coefficients, group, groups)
            other = wp.tile(value)[lane ^ 1]
            if lane % 2 == 0 and q < order:
                out[q, i] = value + other
    return True


@wp.func
def tile_edge_nodes(m: MapData, i: int, j: int, mid: C, lane: int, out: wp.array2d[D], groups: wp.array[D]):
    """Assign an entire tile to one edge and report whether its expansion was used."""
    return edge_nodes(m, i, j, mid, lane, wp.block_dim(), out, groups)
