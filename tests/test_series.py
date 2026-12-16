"""Compare the optional disk power series to direct quadrature."""

import math

import numpy as np
import pytest
import warp as wp

from warp_sc import DiskBatch, DiskMap, HplMap, Polygon, as_complex, to_numpy
from warp_sc.series import DiskSeries, DiskSeriesData, _series_root, series_inverse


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
    series = DiskSeries(square, degree=97)
    # Integrate f'/c = (1-z^4)^(-1/2) across several lane strides.
    expected = np.zeros(97)
    expected[::4] = [math.comb(2 * k, k) / (4**k * (4 * k + 1)) for k in range(25)]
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


@pytest.mark.parametrize("device", wp.get_devices())
def test_parallel_anchor_and_validation(device):
    """Resolve equal radii by original vertex order and propagate failures from any lane."""
    n = 260
    t = np.exp(2j * np.pi * np.arange(1, n + 1) / n)
    batch = DiskBatch([as_complex(t, device)])
    np.testing.assert_array_equal(batch.solve().numpy(), True)
    m = batch.maps[0]
    series = DiskSeries(m, initialize=False)
    # Three axial vertices have exactly equal, slightly smaller radii.
    # Vertex 64 precedes 129 even though lane 1 visits the latter.
    eps = np.finfo(float).eps
    z = t.copy()
    z[[64, 129, 259]] = (1 - 4 * eps) * np.array([1j, -1, 1])
    wp.copy(m.z, as_complex(z, device))
    np.testing.assert_array_equal(series.refresh().numpy(), True)
    np.testing.assert_array_equal(series._anchor.numpy(), 64)
    z[259] = 1 - 5 * eps
    wp.copy(m.z, as_complex(z, device))
    np.testing.assert_array_equal(series.refresh().numpy(), True)
    np.testing.assert_array_equal(series._anchor.numpy(), 259)

    z[253] *= 0.99
    wp.copy(m.z, as_complex(z, device))
    np.testing.assert_array_equal(series.refresh().numpy(), False)
    wp.copy(m.z, as_complex(t, device))
    np.testing.assert_array_equal(series.refresh().numpy(), True)
    # A failed quadrature row invalidates the series after validation.
    q = m.q.numpy().copy()
    q[-1, n + 1 :] = np.nan
    wp.copy(m.q, wp.array(q, dtype=wp.float64, device=device))
    np.testing.assert_array_equal(series.refresh().numpy(), False)
    rejected, valid = query(series, [0], 1e-10)
    np.testing.assert_array_equal(valid, False)
    np.testing.assert_array_equal(np.isnan(rejected), True)


@wp.kernel
def _prefix_kernel(
    series: DiskSeriesData,
    points: wp.array[wp.vec2d],
    tol: wp.float64,
    roots: wp.array[wp.vec2d],
):
    i = wp.tid()
    root, _ok = series_inverse(series, points[i], tol)
    roots[i] = root


@wp.kernel(enable_backward=False)
def _degree_kernel(series: DiskSeriesData, points: wp.array[wp.vec2d], tol: wp.float64, degrees: wp.array[int]):
    i = wp.tid()
    _root, ok, degree = _series_root(series, points[i], tol)
    degrees[i] = wp.where(ok, degree, 0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_short_series(device):
    """Use a bounded prefix on smooth maps and differentiate the accepted polynomial."""
    t = np.exp(2j * np.pi * np.arange(1, 129) / 128)
    batch = DiskBatch([as_complex(t + 0.03 * t**3, device)], order=12)
    np.testing.assert_array_equal(batch.solve(1e-9, 48, 256, distributed=True).numpy(), True)
    series = DiskSeries(batch.maps[0])
    data = series.data
    full = to_numpy(data.coefficients)
    prefix = int(data._prefix.numpy()[0])
    np.testing.assert_array_less(prefix, len(full) // 2 + 1)
    np.testing.assert_array_less(np.sum(np.abs(full[prefix:])), 1e-14)

    targets = np.array([0.36 + 0.37j, -0.41j])
    points = as_complex(targets, device)
    points.requires_grad = True
    roots = wp.empty_like(points, requires_grad=True)
    degrees = wp.empty(points.size, dtype=int, device=device)
    for tol, expected in ((1e-10, prefix), (1e-13, len(full))):
        wp.launch(_degree_kernel, points.size, inputs=[data, points, tol, degrees], device=device)
        np.testing.assert_array_equal(degrees.numpy(), expected)

    with wp.Tape() as tape:
        wp.launch(_prefix_kernel, points.size, inputs=[data, points, 1e-10], outputs=[roots], device=device)
    seeds = np.array([0.6 - 0.4j, 0.1 + 0.9j])
    tape.backward(grads={roots: as_complex(seeds, device)})
    z = to_numpy(roots)
    c = to_numpy(data.constant)[0]
    normalized = (targets - to_numpy(data.center)[0]) / c
    residual = np.abs(np.polynomial.polynomial.polyval(z, np.r_[0, full]) - normalized)
    tail = np.abs(z) ** (len(full) + 1) / (1 - np.abs(z))
    np.testing.assert_array_less(residual + tail, 1e-10)
    slope = c * np.polynomial.polynomial.polyval(z, np.arange(1, prefix + 1) * full[:prefix])
    np.testing.assert_allclose(to_numpy(points.grad), seeds / slope.conj(), rtol=0, atol=1e-13)

    # Reuse the same graph after a geometry change that introduces high harmonics.
    def refresh():
        series.refresh()
        wp.launch(_degree_kernel, points.size, inputs=[data, points, 1e-10, degrees], device=device)

    refresh()
    if device.is_cuda:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            refresh()
        wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(degrees.numpy(), prefix)
    wp.copy(batch.maps[0].w, as_complex(t + 0.0001 * t**61, device))
    np.testing.assert_array_equal(batch.solve(1e-9, 48, 256, distributed=True).numpy(), True)
    if device.is_cuda:
        wp.capture_launch(capture.graph)
    else:
        refresh()
    np.testing.assert_array_equal(degrees.numpy(), len(full))


@pytest.mark.parametrize("device", wp.get_devices())
def test_series_retry_adjoint(device):
    """Retry a marginal short series and differentiate exactly the terms used in each case."""
    # P(z) = z + i*1e-16*z² has a nonzero imaginary slope even at a real root.
    # The true second term fits within the conservative per-term cutoff.
    data = DiskSeriesData()
    data.center = as_complex([0], device)
    data.constant = as_complex([1], device)
    data.coefficients = as_complex(np.r_[1, 1e-16j, np.zeros(94)], device)
    data.valid = wp.ones(1, dtype=bool, device=device)
    degrees = wp.empty(1, dtype=int, device=device)
    points = as_complex([0.75], device)
    points.requires_grad = True
    roots = wp.empty_like(points, requires_grad=True)

    def check(tol, expected_degree, expected_imag):
        wp.launch(_degree_kernel, 1, inputs=[data, points, tol, degrees], device=device)
        np.testing.assert_array_equal(degrees.numpy(), expected_degree)
        points.grad.zero_()
        with wp.Tape() as tape:
            wp.launch(_prefix_kernel, 1, inputs=[data, points, tol], outputs=[roots], device=device)
        tape.backward(grads={roots: as_complex([1], device)})
        np.testing.assert_allclose(to_numpy(points.grad).imag, expected_imag, atol=1e-30, rtol=0)

    # Hand-built snapshots without prefix metadata use every term.
    check(1e-10, 96, 1.5e-16)
    data._prefix = wp.ones(1, dtype=int, device=device)
    check(1e-10, 1, 0.0)
    # Leave less than 1e-14 * 0.75² for the omitted part, but enough for
    # the actual residual when evaluated with the full polynomial.
    check(0.75**97 / 0.25 + 2e-15, 96, 1.5e-16)
