"""Compare the optional disk power series to direct quadrature."""

import numpy as np
import pytest
import warp as wp

from warp_sc import DiskBatch, DiskMap, HplMap, Polygon, as_complex, to_numpy
from warp_sc.series import DiskSeries, DiskSeriesData, series_inverse


@wp.kernel(enable_backward=False)
def _invert(
    s: DiskSeriesData, points: wp.array[wp.vec2d], tol: wp.float64, out: wp.array[wp.vec2d], ok: wp.array[bool]
):
    i = wp.tid()
    value, valid = series_inverse(s, points[i], tol)
    out[i] = value
    ok[i] = valid


def query(s, points, tol):
    p = as_complex(points, s.device)
    output = wp.empty_like(p)
    ok = wp.empty(p.size, dtype=bool, device=s.device)
    wp.launch(_invert, p.size, [s.data, p, tol, output, ok], device=s.device)
    return to_numpy(output), ok.numpy()


@pytest.mark.parametrize("device", wp.get_devices())
def test_series_inverse(device):
    """Match direct inverse queries and reject points beyond the certified radius."""
    polygon = Polygon([0, 1, 1.2 + 0.8j, 0.5 + 1j, 0.1 + 0.7j], device=device)
    mapping = DiskMap(polygon, tol=1e-12)
    series = DiskSeries(mapping.data)
    z = np.linspace(0, 0.74, 61) * np.exp(1j * np.arange(61))
    w = mapping.eval(z)
    actual, ok = query(series, w, 1e-10)
    np.testing.assert_array_equal(ok, True)
    np.testing.assert_allclose(actual, mapping.evalinv(w), atol=4e-10, rtol=0)
    np.testing.assert_allclose(mapping.eval(actual), w, atol=1e-10 * abs(mapping.constant) + 2e-12, rtol=0)
    rejected, ok = query(series, [mapping.eval([0.95])[0], np.nan, np.inf, 10j], 1e-10)
    np.testing.assert_array_equal(ok, False)
    np.testing.assert_array_equal(np.isnan(rejected), True)


@pytest.mark.parametrize("device", wp.get_devices())
def test_series_coefficients_and_tail(device):
    """Check the square's exact expansion and reject zero residual with a large tail."""
    square = DiskMap(Polygon([0, 1, 1 + 1j, 1j], device=device), tol=1e-12)
    series = DiskSeries(square, degree=9)
    # For this normalization f'/c = (1-z^4)^(-1/2).
    expected = [1, 0, 0, 0, 1 / 10, 0, 0, 0, 1 / 24]
    np.testing.assert_allclose(to_numpy(series.data.coefficients), expected, rtol=0, atol=1e-12)

    linear = DiskSeries(square, degree=1)
    point = to_numpy(linear.data.center) + 0.1 * square.constant
    # P(z)=z already has zero residual. Its majorant tail is 1/90.
    accepted, valid = query(linear, point, 0.012)
    np.testing.assert_array_equal(valid, True)
    np.testing.assert_allclose(accepted, [0.1], atol=1e-15, rtol=0)
    for tol in [0.01, 0, -1, np.nan, np.inf]:
        rejected, valid = query(linear, point, tol)
        np.testing.assert_array_equal(valid, False)
        np.testing.assert_array_equal(np.isnan(rejected), True)


def test_unsupported_series():
    """Reject unsupported domains and invalid polynomial degrees explicitly."""
    square = Polygon([0, 1, 1 + 1j, 1j], device="cpu")
    with pytest.raises(ValueError, match="convex"):
        DiskSeries(DiskMap(Polygon([1j, -1 + 1j, -1 - 1j, 1 - 1j, 1, 0], device="cpu")))
    with pytest.raises(ValueError, match="disk map"):
        DiskSeries(HplMap(square).data)
    with pytest.raises(ValueError, match="degree"):
        DiskSeries(DiskMap(square).data, 0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_series_refresh(device):
    """Capture refresh with queries and check for stale results after valid and invalid updates."""
    vertices = np.array([0, 1, 1 + 1j, 1j])
    batch = DiskBatch([as_complex(vertices, device)])
    series = DiskSeries(batch.maps[0], initialize=False)
    z = np.array([0.17j, 0.3 - 0.5j])
    w = DiskMap(Polygon(vertices, device=device), tol=1e-12).eval(z)
    points = as_complex(w, device)
    output = wp.empty_like(points)
    valid = wp.empty(points.size, dtype=bool, device=device)

    def evaluate():
        wp.launch(_invert, points.size, [series.data, points, 1e-10, output, valid], device=device)

    evaluate()
    np.testing.assert_array_equal(valid.numpy(), False)

    def pipeline():
        batch.solve()
        series.refresh()
        evaluate()

    pipeline()
    np.testing.assert_array_equal(valid.numpy(), True)
    if device.is_cuda:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            pipeline()

    def replay():
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            pipeline()

    translation = 1 + 2j
    wp.copy(batch.maps[0].w, as_complex(vertices + translation, device))
    wp.copy(points, as_complex(w + translation, device))
    replay()
    np.testing.assert_array_equal(valid.numpy(), True)
    np.testing.assert_allclose(to_numpy(output), z, atol=2e-10, rtol=0)
    # A clockwise polygon invalidates the solve and all subsequent queries.
    wp.copy(batch.maps[0].w, as_complex(vertices[::-1], device))
    replay()
    np.testing.assert_array_equal(valid.numpy(), False)
    np.testing.assert_array_equal(np.isnan(to_numpy(output)), True)


@pytest.mark.parametrize("device", wp.get_devices())
def test_panel_center(device):
    """Cross multiple integration panels and the block size in parallel center evaluation."""
    t = np.exp(2j * np.pi * np.arange(1, 259) / 258)
    batch = DiskBatch([as_complex(t + 0.03 * t**3, device)], order=12)
    np.testing.assert_equal(batch.solve(tol=1.0e-9, distributed=True).numpy()[0], True)
    m = batch.maps[0]
    series = DiskSeries(m)
    points = np.array([0.4 + 0.1j, 0.1 - 0.41j])
    result, ok = query(series, points, 1e-10)
    np.testing.assert_array_equal(ok, True)
    from warp_sc.canonical import _query

    inputs = as_complex(np.r_[0j, result], device)
    values = wp.empty_like(inputs)
    flags = wp.empty(inputs.size, dtype=bool, device=device)
    wp.launch(_query, inputs.size, inputs=[m, inputs, 0, values, flags], device=device)
    np.testing.assert_allclose(to_numpy(series.data.center)[0], to_numpy(values)[0], atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(to_numpy(values)[1:], points, atol=1.0e-8, rtol=0)
