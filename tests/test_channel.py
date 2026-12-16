"""Check direct strip-domain solves for rectangle maps of long channels."""

import numpy as np
import pytest
import warp as wp

import warp_sc as sc
from warp_sc.strip import _accuracy, stquad

from .test_strip_batch import _evaluate


@wp.kernel(enable_backward=False)
def _reference_kernel(s: sc.StripData, halves: wp.array[wp.vec2d]):
    i = wp.tid()
    j = (i + 1) % s.z.shape[0]
    mid = (s.z[i] + s.z[j]) * wp.float64(0.5)
    halves[i] = stquad(s, s.z[i], mid, i, s.z[i][1] == s.z[j][1])


@pytest.mark.parametrize("device", wp.get_cuda_devices())
def test_channel_tile_integrals(device):
    """Compare adaptive CUDA half-edge integrals against scalar quadrature across two sets of rows."""
    # The 17th node needs a second pass. The long gap after a short
    # segment forces panel subdivision on the lower chain.
    vertices = sc.as_complex([0, 4, 4.01, 60, 68, 68 + 1j, 44 + 1.1j, 30 + 1.1j, 8 + 1j, 1j], device)
    batch = sc.RectBatch([vertices], [(1, 5, 6, 10)], order=17)
    np.testing.assert_array_equal(batch.solve_channel().numpy(), True)
    reference = wp.empty_like(vertices)
    wp.launch(_reference_kernel, vertices.size, inputs=[batch.maps[0], reference], device=device)
    # Each tile leaves one of the two oriented integrals in disk scratch.
    actual = sc.to_numpy(batch._disk.maps[0].z)
    np.testing.assert_allclose(actual, sc.to_numpy(reference), atol=0, rtol=5e-11)


@pytest.mark.parametrize("device", wp.get_devices())
def test_long_channels(device):
    """Recover an exact 68-to-1 rectangle and round-trip a nonuniform constriction in the same batch."""
    # Unequal samples and a cyclic shift exercise both ends of the input array.
    bottom = np.linspace(0, 68, 32)
    top = np.linspace(68, 0, 41) + 1j
    straight = np.r_[bottom, top]
    labels = np.array([1, len(bottom), len(bottom) + 1, len(straight)])
    shifted = np.roll(straight, 11)
    labels = (labels + 10) % len(straight) + 1

    x = np.linspace(-1, 1, 51)
    side = 10 * x - 1j * (1 - 0.85 * np.exp(-3 * x**2))
    curved = np.r_[side, side[::-1].conj()]
    batch = sc.RectBatch([sc.as_complex(v, device) for v in (shifted, curved)], [labels, (1, 51, 52, 102)], order=8)
    np.testing.assert_array_equal(batch.solve_channel().numpy(), True)
    reports = batch.diagnostics.numpy()
    np.testing.assert_array_equal(reports["code"], 0)
    np.testing.assert_array_less(reports["error"], 1e-9)
    np.testing.assert_array_less(0, reports["min_gap"])
    np.testing.assert_array_less(1, reports["iterations"])
    np.testing.assert_array_less(reports["iterations"], 60)

    rectangle, channel = batch.maps
    np.testing.assert_array_equal(sc.to_numpy(rectangle.w), straight)
    _, k, kp = rectangle.periods.numpy()[0]
    np.testing.assert_allclose(kp / (2 * k), 68, atol=2e-8, rtol=0)
    expected = k + 2j * k * straight
    np.testing.assert_allclose(sc.to_numpy(rectangle.rect_z), expected, atol=5e-8, rtol=0)
    targets = np.array([0.25 + 0.8j, 34 + 0.5j, 67.89 + 0.3j])
    np.testing.assert_allclose(_evaluate(rectangle, k + 2j * k * targets), targets, atol=2e-8, rtol=0)

    error = wp.empty(1, dtype=wp.float64, device=device)
    wp.launch(_accuracy, 1, inputs=[channel, error], device=device)
    np.testing.assert_array_less(error.numpy(), 1e-7)
    points = [-9.7 + 0.51j, 0.04j, 8 - 0.66j]
    z = _evaluate(channel, points, 1)
    np.testing.assert_allclose(_evaluate(channel, z), points, atol=1.1e-10, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_channel_end_inverse(device):
    """Invert interior points near both wide ends of a long constricted channel."""
    x = np.linspace(-32, 32, 41)
    t = np.clip((np.abs(x) - 8) / 20, 0, 1)
    side = x - 1j * (0.2 + 2.8 * t * t * (3 - 2 * t))
    vertices = sc.as_complex(np.r_[side, side[::-1].conj()], device)
    batch = sc.RectBatch([vertices], [(1, 41, 42, 82)], order=8)
    np.testing.assert_array_equal(batch.solve_channel().numpy(), True)
    # Moving every Newton seed a fixed fraction toward the rectangle
    # center leaves no starting guesses close enough to either end.
    points = [31 + 0.3j, 31.9 + 0.4j, -31.9 - 0.3j]
    mapping = batch.maps[0]
    z = _evaluate(mapping, points, 1)
    np.testing.assert_allclose(_evaluate(mapping, z), points, atol=1.1e-10, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_channel_failures(device):
    """Distinguish invalid geometry, crowding, numerical range and iteration exhaustion."""
    box = np.array([0, 1, 1 + 1j, 1j])
    polygons = [box, box[::-1], [0, 0, 1 + 1j, 1j], [0, 120, 120 + 1j, 1j], [0, 0.005, 1, 1 + 1j, 1j]]
    batch = sc.RectBatch([sc.as_complex(v, device) for v in polygons], [(1, 2, 3, 4)] * 4 + [(1, 3, 4, 5)], order=4)
    np.testing.assert_array_equal(batch.solve_channel(tol=1e-5).numpy(), [True, False, False, False, False])
    np.testing.assert_array_equal(batch.diagnostics.numpy()["code"], [0, 1, 1, 4, 3])
    np.testing.assert_array_equal(batch.solve_channel(maxiter=1).numpy(), False)
    np.testing.assert_array_equal(batch.diagnostics.numpy()["code"], [2, 1, 1, 2, 2])
    for mapping in batch.maps:
        np.testing.assert_array_equal(np.isnan(mapping.periods.numpy()), True)
        np.testing.assert_array_equal(np.isnan(mapping.constant.numpy()), True)


def test_channel_validation():
    """Reject unsupported end topology and invalid iteration settings before launch."""
    vertices = sc.as_complex([0, 4, 4 + 0.5j, 4 + 1j, 1j], "cpu")
    with pytest.raises(ValueError, match="single edge"):
        sc.RectBatch([vertices], [(1, 2, 4, 5)]).solve_channel()
    batch = sc.RectBatch([vertices], [(1, 2, 3, 5)])
    with pytest.raises(ValueError, match="tolerance"):
        batch.solve_channel(tol=np.nan)
    with pytest.raises(ValueError, match="iteration"):
        batch.solve_channel(maxiter=0)


@pytest.mark.parametrize("device", wp.get_cuda_devices())
def test_channel_replay(device):
    """Invalidate stale maps and recover after changing both channel shape and scale in a CUDA graph."""
    box = np.array([0, 42, 42 + 1j, 1j])
    v = sc.as_complex(box, device)
    batch = sc.RectBatch([v], [(1, 2, 3, 4)])
    with wp.ScopedDevice(device):
        batch.solve_channel()
        with wp.ScopedCapture() as capture:
            batch.solve_channel()
        for length in (42, -1, 65):
            target = np.array([0, length, length + 1j, 1j]) * (1 + 2j)
            wp.copy(v, sc.as_complex(target, device))
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(batch.status.numpy(), length > 0)
            m = batch.maps[0]
            if length < 0:
                np.testing.assert_array_equal(np.isnan(m.constant.numpy()), True)
                np.testing.assert_array_equal(batch.diagnostics.numpy()["iterations"], 0)
            else:
                _, k, kp = m.periods.numpy()[0]
                np.testing.assert_allclose(kp / (2 * k), length, atol=1e-7, rtol=0)
                np.testing.assert_allclose(_evaluate(m, [0.5j * kp]), target.mean(), atol=1e-7, rtol=0)
