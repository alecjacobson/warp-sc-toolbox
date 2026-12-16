"""Check solver dispatch, mixed sizes and replay with reused moment storage."""

import numpy as np
import pytest
import warp as wp

import warp_sc as sc


@pytest.mark.parametrize("device", wp.get_devices())
def test_packed_disk_batch(device):
    """Check the scalar node schedule on a batch with more than 512 edges."""
    w = np.array([4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j], complex)
    shape = sc.as_complex(w, device)
    batch = sc.DiskBatch([shape] * 86 + [sc.as_complex(w[::-1], device)], order=8)
    np.testing.assert_array_equal(batch.solve(distributed=True).numpy(), [True] * 86 + [False])
    single = sc.DiskBatch([shape], order=8)
    np.testing.assert_array_equal(single.solve(distributed=True).numpy(), True)
    for index in (0, 85):
        np.testing.assert_allclose(sc.to_numpy(batch.maps[index].z), sc.to_numpy(single.maps[0].z), atol=1e-12, rtol=0)


@pytest.mark.parametrize("device", wp.get_cuda_devices())
def test_grouped_solve_replay(device):
    """Rebuild the grouped expansion after invalidation and replay with changed geometry."""
    n = 2051
    t = np.exp(2j * np.pi * np.arange(1, n + 1) / n)
    polygon = sc.as_complex(t, device)
    square = sc.as_complex([0, 1, 1 + 1j, 1j], device)
    # Cover a partial group and a second pass of the paired-lane loop.
    batch = sc.DiskBatch([polygon, square], order=17)

    def solve():
        batch.solve(tol=1e-9, maxiter=48, block_dim=256, distributed=True)

    with wp.ScopedDevice(device):
        solve()
        with wp.ScopedCapture() as capture:
            solve()
        for values, valid in [(t, True), (t[::-1], False), (t + 0.03 * t**3, True)]:
            wp.copy(polygon, sc.as_complex(values, device))
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(batch.status.numpy(), [valid, True])
            np.testing.assert_allclose(sc.to_numpy(batch.maps[1].z), [1j, -1, -1j, 1], rtol=0, atol=1e-13)
            if valid:
                np.testing.assert_array_less(batch._storage[0].error.numpy(), 1e-9)
                mirror = sc.DiskBatch([polygon], order=17)
                np.testing.assert_array_equal(mirror.solve(1e-9, 48, 256, distributed=True).numpy(), True)
                np.testing.assert_array_equal(sc.to_numpy(batch.maps[0].z), sc.to_numpy(mirror.maps[0].z))
            else:
                np.testing.assert_array_equal(np.isnan(sc.to_numpy(batch.maps[0].c)), True)
