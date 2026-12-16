"""Cooperative placement of disk prevertices from positive angular gaps."""

import warp as wp

from .core import EPS, PI, C, D, cis


@wp.func
def tile_place_disk(z: wp.array[C], gap: wp.array[D], lane: int):
    """Place the final prevertex at 1 and report whether all gaps are resolved.

    Each block owns one pair of equal-length arrays with at least three
    elements. Every lane participates, including lanes with empty segments.
    Gap i is the counterclockwise distance from vertex i to vertex i+1
    before normalizing one complete turn.
    """
    n = gap.shape[0]
    chunk = (n - 1) // wp.block_dim() + 1
    start = lane * chunk
    stop = wp.min(n, start + chunk)
    # Rotate by one so the first angle includes the gap across the seam.
    subtotal = D(0)
    minimum = D(wp.inf)
    for i in range(start, stop):
        length = gap[wp.where(i == 0, n - 1, i - 1)]
        subtotal += length
        minimum = wp.min(minimum, length)

    # Warp's built-in tile scan only supports 32-bit values. Scan the
    # segment sums in FP64, doubling the covered span on every pass.
    active = (n - 1) // chunk + 1
    stride = wp.int32(1)
    while stride < active:
        previous = wp.tile(subtotal)
        addend = previous[wp.max(0, lane - stride)]
        if lane >= stride:
            subtotal += addend
        stride *= 2
    prefixes = wp.tile(subtotal)
    total = prefixes[active - 1]
    offset = prefixes[wp.max(0, lane - 1)]
    if lane == 0:
        offset = D(0)
    if not wp.isfinite(total) or total <= D(0):
        return False

    # Accumulate the local prefix separately to avoid adding small gaps
    # repeatedly to a much larger offset. Keep the seam exactly at 1.
    local = D(0)
    for i in range(start, stop):
        local += gap[wp.where(i == 0, n - 1, i - 1)]
        if i == n - 1:
            z[i] = C(D(1), D(0))
        else:
            z[i] = cis(D(2) * PI * ((offset + local) / total))

    # Also synchronize writes before other lanes use neighboring prevertices.
    smallest = wp.tile_min(wp.tile(minimum))[0]
    return smallest / total > D(8) * EPS
