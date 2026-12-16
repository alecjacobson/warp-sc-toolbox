"""Check boundary inverses and area scales on straight and tapered channels."""

import numpy as np
import pytest
import warp as wp

import warp_sc as sc

from .test_strip_batch import _evaluate


@wp.kernel(enable_backward=False)
def _boundary_kernel(
    table: sc.RectBoundaryData,
    points: wp.array[wp.vec2d],
    preimages: wp.array[wp.vec2d],
    determinants: wp.array[wp.float64],
    valid: wp.array[bool],
):
    i = wp.tid()
    z, det, ok = sc.rect_boundary_inverse(table, points[i])
    preimages[i] = z
    determinants[i] = det
    valid[i] = ok


def _outputs(points):
    return tuple(wp.empty(points.size, dtype=dtype, device=points.device) for dtype in (wp.vec2d, wp.float64, bool))


@pytest.mark.parametrize("device", wp.get_devices())
def test_affine_boundary(device):
    """Recover a constant inverse area scale on long sides and both end caps, including their midpoints."""
    # A large translation must not widen the boundary tolerance enough
    # to accept the interior point halfway between the two long sides.
    shift = 1j * 2**49
    vertices = sc.as_complex(shift + np.array([0, 64, 64 + 1j, 1j]), device)
    batch = sc.RectBatch([vertices], [(1, 2, 3, 4)])
    np.testing.assert_array_equal(batch.solve_channel().numpy(), True)
    mapping = batch.maps[0]
    table = sc.RectBoundary(mapping, order=24)
    # The last point rounds to the endpoint if projected from x=64.
    targets = np.array([0.01, 32, 51 + 1j, 0.25j, 0.5j, 64 + 0.5j, 64 + 0.875j, 1e-18 + 1j])
    rejected = [0, 64 + 1j, 0.5 + 0.5j, 64.1, -1j, np.nan]
    points = sc.as_complex(shift + np.r_[targets, rejected], device)
    z, det, valid = _outputs(points)
    wp.launch(_boundary_kernel, points.size, [table.data, points, z, det, valid], device=device)
    n = targets.size
    k = mapping.periods.numpy()[0, 1]
    np.testing.assert_array_equal(valid.numpy()[:n], True)
    np.testing.assert_allclose(sc.to_numpy(z)[:n], k + 2j * k * targets, atol=1e-7, rtol=0)
    np.testing.assert_allclose(sc.to_numpy(z)[n - 1].imag, 2 * k * targets[-1].real, rtol=1e-7)
    np.testing.assert_allclose(det.numpy()[:n], (2 * k) ** 2, rtol=1e-7)
    np.testing.assert_array_equal(valid.numpy()[n:], False)
    np.testing.assert_array_equal(np.isnan(z.numpy()[n:]), True)
    np.testing.assert_array_equal(np.isnan(det.numpy()[n:]), True)


@pytest.mark.parametrize("device", wp.get_devices())
def test_tapered_boundary(device):
    """Check both halves of every edge against the forward map and its analytic derivative."""
    x = np.linspace(-4, 4, 13)
    lower = x - 1j * (0.75 + 0.25 * (x / 4) ** 2)
    upper = x + 1j * (0.5 + 0.45 * (x / 4) ** 2)
    w = np.r_[lower, upper[::-1]]
    batch = sc.RectBatch([sc.as_complex(w, device)], [(1, 13, 14, 26)])
    np.testing.assert_array_equal(batch.solve_channel().numpy(), True)
    mapping = batch.maps[0]
    coarse = sc.RectBoundary(mapping, order=8, initialize=False)
    np.testing.assert_array_equal(coarse.refresh().numpy(), False)
    table = sc.RectBoundary(mapping, order=24)
    targets = (w + np.array([[0.12], [0.84]]) * (np.roll(w, -1) - w)).ravel()
    points = sc.as_complex(targets, device)
    z, det, valid = _outputs(points)
    wp.launch(_boundary_kernel, points.size, [table.data, points, z, det, valid], device=device)
    np.testing.assert_array_equal(valid.numpy(), True)
    np.testing.assert_allclose(_evaluate(mapping, sc.to_numpy(z)), targets, atol=1e-7, rtol=0)
    derivative = _evaluate(mapping, sc.to_numpy(z), 2)
    np.testing.assert_allclose(det.numpy(), 1 / abs(derivative) ** 2, rtol=1e-7)


@pytest.mark.parametrize("device", wp.get_cuda_devices())
def test_boundary_replay(device):
    """Invalidate a captured boundary query after a failed solve and recover at a new scale."""
    box = np.array([0, 16, 16 + 1j, 1j])
    vertices = sc.as_complex(box, device)
    points = sc.as_complex([1], device)
    batch = sc.RectBatch([vertices], [(1, 2, 3, 4)])
    table = sc.RectBoundary(batch.maps[0], order=24, initialize=False)
    z, det, valid = _outputs(points)

    def pipeline():
        batch.solve_channel()
        table.refresh()
        wp.launch(_boundary_kernel, points.size, [table.data, points, z, det, valid], device=device)

    with wp.ScopedDevice(device):
        pipeline()
        with wp.ScopedCapture() as capture:
            pipeline()
        for scale in (1, 0, 2):
            wp.copy(vertices, sc.as_complex(scale * box, device))
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(batch.status.numpy(), scale > 0)
            np.testing.assert_array_equal(table.data.valid.numpy(), scale > 0)
            np.testing.assert_array_equal(valid.numpy(), scale > 0)
            if scale:
                k = batch.maps[0].periods.numpy()[0, 1]
                np.testing.assert_allclose(det.numpy(), (2 * k / scale) ** 2, rtol=1e-7)
            else:
                np.testing.assert_array_equal(np.isnan(z.numpy()), True)
                np.testing.assert_array_equal(np.isnan(det.numpy()), True)


def test_direct_rectangle_table():
    """Build from a host rectangle and check the determinant near a non-right corner."""
    polygon = sc.Polygon([0, 2, 1.5 + 1j, 1j], device="cpu")
    mapping = sc.RectMap(polygon, [1, 2, 3, 4], 1e-10)
    with pytest.raises(ValueError, match="order"):
        sc.RectBoundary(mapping, 7)
    table = sc.RectBoundary(mapping)
    targets = np.array([1.999, 1.8 + 0.4j, 0.3 + 1j, 0.25j])
    points = sc.as_complex(targets, "cpu")
    z, det, valid = _outputs(points)
    wp.launch(_boundary_kernel, points.size, [table.data, points, z, det, valid], device="cpu")
    np.testing.assert_array_equal(valid.numpy(), True)
    np.testing.assert_allclose(mapping.eval(sc.to_numpy(z)), targets, atol=1e-8, rtol=0)
    np.testing.assert_allclose(det.numpy(), 1 / abs(mapping.evaldiff(sc.to_numpy(z))) ** 2, rtol=1e-7)
