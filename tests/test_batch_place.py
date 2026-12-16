"""Validate placement against a high-precision prefix in cyclic order."""

import numpy as np
import pytest
import warp as wp

from warp_sc.batch_place import tile_place_disk
from warp_sc.core import C, D, to_numpy


@wp.kernel(enable_backward=False)
def _place_kernel(z: wp.array[C], gap: wp.array[D], status: wp.array[bool]):
    _instance, lane = wp.tid()
    valid = tile_place_disk(z, gap, lane)
    status[lane] = valid


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("block_dim", [32, 128, 256, 512])
def test_place(device, block_dim):
    """Match FP64 prefixes for partial segments, tiny arcs and idle lanes."""
    rng = np.random.default_rng(338)
    for n in [4, 33, 128, 531, 10_000]:
        values = rng.uniform(0.1, 1, size=n)
        values[n // 2] = 3e-10
        gap = wp.array(values, dtype=D, device=device)
        z = wp.empty(n, dtype=C, device=device)
        ok = wp.zeros(block_dim, dtype=bool, device=device)
        wp.launch_tiled(_place_kernel, dim=1, inputs=[z, gap, ok], block_dim=block_dim, device=device)
        np.testing.assert_array_equal(ok.numpy()[: block_dim if device.is_cuda else 1], True)
        prefix = np.cumsum(np.roll(values, 1), dtype=np.longdouble)
        expected = np.exp(2j * np.pi * prefix / prefix[-1])
        actual = to_numpy(z)
        np.testing.assert_allclose(actual, expected, atol=6e-14, rtol=0)
        np.testing.assert_equal(actual[-1], 1)
        np.testing.assert_array_less(0.0, np.angle(np.roll(actual, -1) / actual))


@pytest.mark.parametrize("device", wp.get_devices())
def test_gap_threshold(device):
    """Replay with changed gaps and require uniform rejection of invalid inputs."""
    n = 257
    block_dim = 128
    gap = wp.ones(n, dtype=D, device=device)
    z = wp.empty(n, dtype=C, device=device)
    ok = wp.empty(block_dim, dtype=bool, device=device)

    def run():
        wp.launch_tiled(_place_kernel, dim=1, inputs=[z, gap, ok], block_dim=block_dim, device=device)

    run()
    if device.is_cuda:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            run()

    # Place the tiny arc on a segment boundary. The other 256 gaps sum
    # exactly to 256. Thresholds refer to the fraction of a complete turn.
    eps = np.finfo(np.float64).eps
    for length in [np.inf, np.nan, -1.0, 0.0, 8 * eps * (n - 1), 9 * eps * (n - 1)]:
        values = np.ones(n)
        values[191] = length
        wp.copy(gap, wp.array(values, dtype=D, device=device))
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            run()
        expected = np.isfinite(length) and length > 8 * eps * (n - 1)
        np.testing.assert_array_equal(ok.numpy()[: block_dim if device.is_cuda else 1], expected)
        if expected:
            actual = to_numpy(z)
            np.testing.assert_array_less(0, np.angle(actual[192] / actual[191]))
