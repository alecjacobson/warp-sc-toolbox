"""Check cooperative disk side-length quadrature against independent adaptive sums."""

import numpy as np
import pytest
import warp as wp

from warp_sc.batch_node import tile_node
from warp_sc.canonical import MapData, _arc_midpoint, dabsquad
from warp_sc.core import D, as_complex, scqdata


@wp.kernel(enable_backward=False)
def _reference_kernel(m: MapData, out: wp.array2d[D]):
    i = wp.tid()
    j = (i + 1) % m.z.shape[0]
    mid = _arc_midpoint(m.z[i], m.z[j])
    out[i, 0] = dabsquad(m, m.z[i], mid, i)
    out[i, 1] = dabsquad(m, m.z[j], mid, j)


@wp.kernel(enable_backward=False)
def _nodes_kernel(m: MapData, out: wp.array3d[D], uniform: wp.array2d[bool]):
    i, q, lane = wp.tid()
    j = (i + 1) % m.z.shape[0]
    mid = _arc_midpoint(m.z[i], m.z[j])
    first = tile_node(m, i, j, mid, q, lane)
    second = tile_node(m, j, i, mid, q, lane)
    lo = wp.tile_min(wp.tile(first + second))[0]
    hi = wp.tile_max(wp.tile(first + second))[0]
    if lane == 0:
        out[i, 0, q] = first
        out[i, 1, q] = second
        uniform[i, q] = lo == hi


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("block_dim", [32, 128])
@pytest.mark.parametrize("n", [5, 143])
def test_tile_node(device, block_dim, n):
    """Check lane agreement, partial strides, both arc directions and adaptive subdivision."""
    order = 10
    angles = np.arange(n) * (2 * np.pi / n)
    z = np.exp(1j * angles)
    beta = -2 / n + 0.05 * np.sin(angles)
    m = MapData()
    m.z = as_complex(z, device)
    m.w = m.z
    m.beta = wp.array(beta, dtype=D, device=device)
    m.q = scqdata(beta, order, device=device)
    values = wp.empty((n, 2, order), dtype=D, device=device)
    uniform = wp.empty((n, order), dtype=bool, device=device)
    reference = wp.empty((n, 2), dtype=D, device=device)

    def launch():
        wp.launch_tiled(_nodes_kernel, dim=(n, order), inputs=[m, values, uniform], block_dim=block_dim, device=device)

    launch()
    if device.is_cuda:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            launch()

    # A tiny gap before and after the edge 1->2 requires both
    # half-arcs to be subdivided. The tiny gaps themselves do not.
    crowded = z.copy()
    crowded[1] = z[0] * np.exp(1e-5j)
    crowded[3] = z[2] * np.exp(1e-5j)
    for nodes in (z, crowded):
        wp.copy(m.z, as_complex(nodes, device))
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            launch()
        wp.launch(_reference_kernel, n, [m, reference], device=device)
        actual = values.numpy()
        np.testing.assert_array_equal(uniform.numpy(), True)
        integral = actual.sum(axis=2)
        expected = reference.numpy()
        if nodes is crowded:
            np.testing.assert_array_equal(actual[1, :, 1:], 0)
            np.testing.assert_array_less(0, actual[1, :, 0])
            np.testing.assert_allclose(integral[1], expected[1], atol=5e-14, rtol=2e-13)
            # On the two 1e-5 arcs, the reference subtracts two
            # absolute angles. Its relative precision scales as eps/gap.
            np.testing.assert_allclose(integral, expected, atol=5e-14, rtol=1e-10)
        else:
            np.testing.assert_array_less(0, actual)
            np.testing.assert_allclose(integral, expected, atol=5e-14, rtol=2e-13)
