"""Cooperative quadrature nodes for the disk side-length iteration."""

import warp as wp

from .canonical import MapData, _arg, dabsquad
from .core import C, D, cis, div, mul


@wp.func
def _log_sum(m: MapData, point: C, singular: int, lane: int, size: int):
    # Each thread owns a strided subset of prevertices. The squared chord
    # length avoids taking a square root for every factor.
    partial = D(0)
    for k in range(lane, m.z.shape[0], size):
        if k != singular:
            partial += m.beta[k] * wp.log(wp.length_sq(point - m.z[k]))
    if size == 1:
        return D(0.5) * partial
    return D(0.5) * wp.tile_sum(wp.tile(partial))[0]


@wp.func
def _crowded_arc(m: MapData, i: int, mid: C, lane: int, size: int, first: int, stop_row: int):
    # Match dabsquad's adaptive panels. Only the first panel starts at
    # a singularity, so subsequent panels use the regular Jacobi column.
    n = m.z.shape[0]
    left = m.z[i]
    angle = _arg(left)
    stop = angle + _arg(div(mid, left))
    singular = int(i)
    total = D(0)
    for panel in range(128):
        if angle == stop:
            return total
        nearest = D(wp.inf)
        for k in range(lane, n, size):
            if k != singular:
                nearest = wp.min(nearest, wp.length_sq(left - m.z[k]))
        radius2 = nearest
        if size > 1:
            radius2 = wp.tile_min(wp.tile(nearest))[0]
        fraction = wp.min(D(1), D(2) * wp.sqrt(radius2 / wp.length_sq(mid - left)))
        if fraction == D(0):
            return D(0)
        half = D(0.5) * fraction * (stop - angle)
        col = wp.where(singular < 0, n, singular)
        factor = wp.abs(half)
        if singular >= 0:
            factor *= wp.pow(factor, m.beta[singular])
        subtotal = D(0)
        for q in range(first, stop_row):
            offset = half * (D(1) + m.q[q, col])
            point = cis(angle + offset)
            log_sum = _log_sum(m, point, singular, lane, size)
            if singular >= 0:
                sinc = D(2) * wp.sin(D(0.5) * offset) / offset
                log_sum += m.beta[singular] * wp.log(wp.abs(sinc))
            subtotal += wp.exp(log_sum) * m.q[q, col + n + 1]
        total += factor * subtotal
        if fraction >= D(1):
            return total
        angle += D(2) * half
        left = cis(angle)
        singular = -1
    return D(wp.nan)


@wp.func
def node(m: MapData, i: int, j: int, mid: C, q: int, lane: int, size: int, split_rows: bool = False) -> D:
    """Return one weighted quadrature contribution from prevertex i to the arc midpoint.

    Pass lane zero and size one for an independent node, or the lane and
    block size for a uniform call from the entire block. Independent CUDA
    nodes on short polygons share adaptive panels by row. Set split_rows
    when each row already has a dedicated block. Otherwise the full
    adaptive integral goes in row zero.
    """
    n = m.z.shape[0]
    other = (2 * i - j + n) % n
    a = m.z[i]
    near = wp.min(wp.length_sq(a - m.z[other]), wp.length_sq(a - m.z[j]))
    if D(4) * near < wp.length_sq(mid - a):
        if split_rows or (size == 1 and wp.block_dim() > 1 and n < 128):
            return _crowded_arc(m, i, mid, lane, size, q, q + 1)
        if q == 0:
            if size == 1:
                return dabsquad(m, a, mid, i)
            return _crowded_arc(m, i, mid, lane, size, 0, m.q.shape[0])
        return D(0)

    half = D(0.5) * _arg(div(mid, a))
    offset = half * (D(1) + m.q[q, i])
    point = mul(a, cis(offset))
    log_sum = _log_sum(m, point, i, lane, size)
    # The singular term is normalized by the distance in angle, which
    # stays accurate even for points very close to the prevertex.
    sinc = D(2) * wp.sin(D(0.5) * offset) / offset
    factor = wp.abs(half) * wp.pow(wp.abs(half) * sinc, m.beta[i])
    return factor * wp.exp(log_sum) * m.q[q, i + n + 1]


@wp.func
def tile_node(m: MapData, i: int, j: int, mid: C, q: int, lane: int):
    """Reduce one half-arc quadrature node across all lanes of a block."""
    return node(m, i, j, mid, q, lane, wp.block_dim())
