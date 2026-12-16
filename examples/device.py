"""Solve two polygons and invert a different point cloud per map.

Run with `uv run python examples/device.py`. The same launch sequence can
be captured once and replayed with new vertices and queries of the same size.
"""

import numpy as np
import warp as wp

import warp_sc as sc


@wp.kernel(enable_backward=False)
def solve_kernel(problems: wp.array[sc.DiskWork], status: wp.array[bool]):
    instance, lane = wp.tid()
    ok = sc.tile_solve_disk(problems[instance], lane, wp.float64(1.0e-8), 100)
    if lane == 0:
        status[instance] = ok


@wp.kernel(enable_backward=False)
def inverse_kernel(
    problems: wp.array[sc.DiskWork],
    solved: wp.array[bool],
    points: wp.array2d[wp.vec2d],
    out: wp.array2d[wp.vec2d],
    valid: wp.array2d[bool],
):
    instance, i = wp.tid()
    if not solved[instance]:
        valid[instance, i] = False
        out[instance, i] = wp.vec2d(wp.float64(wp.nan), wp.float64(wp.nan))
        return
    z, ok = sc.inverse_map(problems[instance].data, points[instance, i])
    out[instance, i] = z
    valid[instance, i] = ok


def pipeline(batch, points, out, valid):
    """Launch both stages on the current stream without synchronizing."""
    wp.launch_tiled(
        solve_kernel, dim=len(batch.maps), inputs=[batch.work, batch.status], block_dim=128, device=batch.device
    )
    wp.launch(
        inverse_kernel, dim=points.shape, inputs=[batch.work, batch.status, points, out, valid], device=batch.device
    )


if __name__ == "__main__":
    vertices = [sc.as_complex([0, 1, 1 + 1j, 1j]), sc.as_complex([0, 2, 2 + 1j, 1 + 1j, 1 + 2j, 2j])]
    batch = sc.DiskBatch(vertices)
    points = sc.as_complex([0.5 + 0.5j, 0.2 + 0.3j, 0.25 + 1.25j, 1.5 + 0.5j]).reshape((2, 2))
    out = wp.empty_like(points)
    valid = wp.empty(points.shape, dtype=bool)
    pipeline(batch, points, out, valid)
    if not valid.numpy().all():
        raise ArithmeticError("Parameter solve or inverse query failed")
    print(sc.to_numpy(out))
