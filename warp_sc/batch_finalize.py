"""Cooperative complex quadrature for the disk map multiplier."""

import warp as wp

from .canonical import MapData, _arc_midpoint
from .core import C, D, cexp, clog, div, mul


@wp.func
def tile_disk_quadrature_rows(m: MapData, anchor: int, stop: C, lane: int, start: int, end: int):
    """Integrate quadrature rows [start, end) from a disk prevertex along a segment.

    Use the same adaptive panels and singular weights as canonical.quadrature.
    Each lane contributes a subset of the factors at every quadrature node.
    Return the integral on all lanes or NaN if the panel limit is exhausted.
    """
    n = m.z.shape[0]
    left = m.z[anchor]
    singular = int(anchor)
    total = C()
    for panel in range(128):
        distance = wp.length_sq(stop - left)
        if distance == D(0):
            return total
        nearest = D(wp.inf)
        for i in range(lane, n, wp.block_dim()):
            if i != singular:
                nearest = wp.min(nearest, wp.length_sq(m.z[i] - left))
        radius2 = wp.tile_min(wp.tile(nearest))[0]
        if radius2 == D(0):
            # A repeated prevertex would leave every subsequent panel at left.
            return C(D(wp.nan), D(wp.nan))
        fraction = wp.min(D(1), D(2) * wp.sqrt(radius2 / distance))
        half = (stop - left) * (D(0.5) * fraction)
        col = wp.where(singular < 0, n, singular)
        factor = D(1)
        if singular >= 0:
            factor = wp.pow(wp.length(half), m.beta[singular])
        subtotal = C()
        for q in range(start, end):
            x = left + half * (D(1) + m.q[q, col])
            log_sum = C()
            for i in range(lane, n, wp.block_dim()):
                if m.beta[i] == D(0):
                    continue
                term = clog(-div(x - m.z[i], m.z[i]))
                if i == singular:
                    term[0] = D(0)
                log_sum += m.beta[i] * term
            real = wp.tile_sum(wp.tile(log_sum[0]))[0]
            imag = wp.tile_sum(wp.tile(log_sum[1]))[0]
            subtotal += m.q[q, col + n + 1] * cexp(C(real, imag))
        total += mul(half, subtotal) * factor
        if fraction >= D(1):
            return total
        left += D(2) * half
        singular = -1
    return C(D(wp.nan), D(wp.nan))


@wp.func
def tile_disk_quadrature(m: MapData, anchor: int, stop: C, lane: int):
    """Integrate all quadrature rows along a segment using the entire tile."""
    return tile_disk_quadrature_rows(m, anchor, stop, lane, 0, m.q.shape[0])


@wp.func
def tile_finalize_disk(m: MapData, lane: int):
    """Set the disk multiplier from the first edge and return success to all lanes."""
    mid = _arc_midpoint(m.z[0], m.z[1])
    edge = tile_disk_quadrature(m, 0, mid, lane) - tile_disk_quadrature(m, 1, mid, lane)
    valid = 0
    if lane == 0:
        m.c[0] = C(D(wp.nan), D(wp.nan))
        if wp.isfinite(edge) and wp.length_sq(edge) > D(0):
            c = div(m.w[1] - m.w[0], edge)
            if wp.isfinite(c) and wp.length_sq(c) > D(0):
                m.c[0] = c
                valid = 1
    return wp.tile_sum(wp.tile(valid))[0] == 1
