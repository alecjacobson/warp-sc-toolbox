"""Check the tiled multiplier against direct adaptive disk quadrature."""

import numpy as np
import pytest
import warp as wp

import warp_sc as sc
from warp_sc.batch_finalize import tile_finalize_disk
from warp_sc.canonical import _arc_midpoint, _edge_integral
from warp_sc.core import C, D, div


@wp.kernel(enable_backward=False)
def _reference_kernel(m: sc.MapData, out: wp.array[C]):
    mid = _arc_midpoint(m.z[0], m.z[1])
    out[0] = div(m.w[1] - m.w[0], _edge_integral(m, 0, 1, mid))


@wp.kernel(enable_backward=False)
def _finalize_kernel(m: sc.MapData, status: wp.array[bool]):
    _, lane = wp.tid()
    ok = tile_finalize_disk(m, lane)
    votes = wp.tile_sum(wp.tile(int(ok)))[0]
    if lane == 0:
        status[0] = votes == wp.block_dim()
        status[1] = votes == 0


@pytest.mark.parametrize("device", wp.get_devices())
def test_tile_finalize_disk(device):
    """Match serial quadrature across multiple lane strides and adaptive panels."""
    n = 263
    z = np.exp(2j * np.pi * np.arange(1, n + 1) / n)
    w = z + 0.03 * z**3
    beta = sc.scangle(w, device)
    m = sc.MapData()
    m.kind = sc.DiskMap.kind
    m.z = sc.as_complex(z, device)
    m.w = sc.as_complex(w, device)
    m.beta = wp.array(beta, dtype=D, device=device)
    m.q = sc.scqdata(beta, 12, device)
    m.c = wp.empty(1, dtype=C, device=device)
    status = wp.empty(2, dtype=bool, device=device)
    reference = wp.empty_like(m.c)

    def launch():
        wp.launch_tiled(_finalize_kernel, dim=1, block_dim=128, inputs=[m, status], device=device)

    launch()
    if device.is_cuda:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            launch()

    # Both endpoints of the first edge need subdivision when their outer
    # neighbors are close. Coincident endpoints must invalidate the result.
    crowded = z.copy()
    crowded[0] = np.exp(1.0e-5j)
    crowded[2] = z[1] * np.exp(1.0e-5j)
    collapsed = z.copy()
    collapsed[0] = collapsed[1] = 1j
    repeated = z.copy()
    repeated[2] = repeated[1]
    for nodes, valid in ((z, True), (collapsed, False), (crowded, True), (repeated, False)):
        wp.copy(m.z, sc.as_complex(nodes, device))
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            launch()
        np.testing.assert_array_equal(status.numpy(), [valid, not valid])
        if valid:
            wp.launch(_reference_kernel, 1, inputs=[m, reference], device=device)
            np.testing.assert_allclose(sc.to_numpy(m.c), sc.to_numpy(reference), rtol=2e-13, atol=1e-14)
        else:
            np.testing.assert_array_equal(np.isnan(sc.to_numpy(m.c)), True)
