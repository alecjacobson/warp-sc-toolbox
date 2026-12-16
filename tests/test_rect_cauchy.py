"""Exercise accelerated rectangle inversion on a nonconvex target and in CUDA graphs."""

import numpy as np
import pytest
import warp as wp

import warp_sc as sc
from benchmarks.hourglass import problem
from warp_sc.strip import _accuracy, _query


@wp.kernel(enable_backward=False)
def _check_kernel(
    mapping: sc.StripData,
    table: sc.RectCauchyData,
    points: wp.array[wp.vec2d],
    preimages: wp.array2d[wp.vec2d],
    valid: wp.array2d[bool],
    residual: wp.array2d[wp.float64],
):
    method, i = wp.tid()
    if method == 0:
        z, ok = sc.rect_cauchy_inverse(table, points[i])
    else:
        z, ok = sc.rect_cauchy_refined(table, points[i])
    preimages[method, i] = z
    valid[method, i] = ok
    if ok:
        residual[method, i] = wp.length(sc.rect_map(mapping, z) - points[i])
    else:
        residual[method, i] = wp.float64(wp.inf)


def _outputs(points):
    shape = (2, points.size)
    return tuple(wp.empty(shape, dtype=dtype, device=points.device) for dtype in (wp.vec2d, bool, wp.float64))


@pytest.mark.parametrize("device", wp.get_devices())
def test_hourglass(device):
    """Invert both lobes and the narrow waist while rejecting points in the exterior notches."""
    w, corners, _ = problem(count=1, waist=0.25)
    np.testing.assert_equal(len(w), 100)
    batch = sc.RectBatch([sc.as_complex(w, device)], [corners], order=8)
    mapping = batch.maps[0]
    table = sc.RectCauchy(mapping, order=12, initialize=False)
    np.testing.assert_array_equal(batch.solve(distributed=True, tol=1e-11, maxiter=100).numpy(), True)
    table.refresh()
    np.testing.assert_array_equal(table.data.valid.numpy(), True)

    # Each vertical pair lies inside opposite lobes. Its midpoint lies
    # outside the waist, so interpolation across the pair would be unsafe.
    lobes = [0.45 + 0.72j, 0.45 - 0.72j, -0.52 + 0.8j, -0.52 - 0.8j]
    waist = [0j, 0.12 + 0.05j, -0.18 - 0.03j]
    vertices = [0, 12]  # A rectangle corner and a reentrant polygon vertex.
    interior = lobes + waist
    rejected = [0.45, -0.52, np.nan]
    points = sc.as_complex(np.r_[interior, w[vertices], rejected], device)
    preimages, valid, residual = _outputs(points)
    wp.launch(_check_kernel, valid.shape, [mapping, table.data, points, preimages, valid, residual], device=device)
    z = sc.to_numpy(preimages)
    end = len(interior) + len(vertices)
    np.testing.assert_array_equal(valid.numpy()[:, :end], True)
    np.testing.assert_array_equal(valid.numpy()[:, end:], False)
    np.testing.assert_array_equal(np.isnan(z[:, end:]), True)
    for method, tolerance in enumerate((1e-8, 1.1e-10)):
        np.testing.assert_array_less(residual.numpy()[method, : len(interior)], tolerance)
        np.testing.assert_array_equal(z[method, len(interior) : end], sc.to_numpy(mapping.rect_z)[vertices])


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("distributed", [False, True])
def test_long_hourglass(device, distributed):
    """Keep the disk solve centered and resolve both ends of a long, thin hourglass."""
    x = np.linspace(-1, 1, 50)
    boundary = np.r_[x - 1j * (0.10 + 0.16 * x * x), (x + 1j * (0.10 + 0.24 * x * x))[::-1]]
    batch = sc.RectBatch([sc.as_complex(boundary, device)], [(1, 50, 51, 100)], order=8)
    solved = batch.solve(tol=1e-9, maxiter=100, distributed=distributed)
    np.testing.assert_array_equal(solved.numpy(), True)
    mapping = batch.maps[0]
    accuracy = wp.empty(1, dtype=wp.float64, device=device)
    wp.launch(_accuracy, 1, inputs=[mapping, accuracy], device=device)
    np.testing.assert_array_less(accuracy.numpy(), 5e-9)
    if device.is_cuda and distributed:
        # Both short ends require subdivision. All rows must contribute
        # instead of leaving the entire adaptive integral in row zero.
        rows = batch._disk._storage[0].off_diagonal.numpy()
        np.testing.assert_array_less(0, rows[:, [49, 99]])

    targets = [0j, 0.5 + 0.1j] + [real + 1j * imag for real in (-0.9998, 0.9998) for imag in (-0.2596, 0.3396)]
    points = sc.as_complex(targets, device)
    table = sc.RectCauchy(mapping, order=12)
    preimages, valid, residual = _outputs(points)
    wp.launch(_check_kernel, valid.shape, [mapping, table.data, points, preimages, valid, residual], device=device)
    np.testing.assert_array_equal(valid.numpy(), True)
    np.testing.assert_array_less(residual.numpy()[0], 1e-8)
    np.testing.assert_array_less(residual.numpy()[1], 1.1e-10)


@pytest.mark.parametrize("device", wp.get_cuda_devices())
def test_cauchy_partial_block(device):
    """Match serial integration with a second pass over rows and two samples in the last block."""
    boundary = sc.as_complex([0, 1, 1 + 1j, 0.45 + 0.85j, 1j], device)
    batch = sc.RectBatch([boundary], [(1, 2, 3, 5)], order=10)
    np.testing.assert_array_equal(batch.solve(tol=1e-10).numpy(), True)
    mapping = batch.maps[0]
    table = sc.RectCauchy(mapping, order=11)
    np.testing.assert_equal(table._sample_blocks, 28)
    expected = wp.empty_like(table.data.w)
    valid = wp.empty(expected.size, dtype=bool, device=device)
    wp.launch(_query, expected.size, inputs=[mapping, table.data.z, 0, expected, valid], device=device)
    np.testing.assert_allclose(sc.to_numpy(table.data.w), sc.to_numpy(expected), atol=1e-11, rtol=0)


@pytest.mark.parametrize("device", wp.get_cuda_devices())
def test_cauchy_graph_replay(device):
    """Invalidate both inverses on a failed captured solve and recover with new geometry."""
    square = np.array([0, 1, 1 + 1j, 1j])
    targets = np.array([0.37 + 0.61j, 0.56 + 0.43j])
    vertices = sc.as_complex(square, device)
    points = sc.as_complex(targets, device)
    batch = sc.RectBatch([vertices], [(1, 2, 3, 4)], order=8)
    mapping = batch.maps[0]
    table = sc.RectCauchy(mapping, order=12, initialize=False)
    preimages, valid, residual = _outputs(points)

    def pipeline():
        batch.solve(tol=1e-11, maxiter=8)
        table.refresh()
        wp.launch(_check_kernel, valid.shape, [mapping, table.data, points, preimages, valid, residual], device=device)

    with wp.ScopedDevice(device):
        pipeline()
        with wp.ScopedCapture() as capture:
            pipeline()
        for polygon, queries, success in [
            (square, targets, True),
            (square[::-1], targets, False),
            (square * 2 + 3j, targets * 2 + 3j, True),
        ]:
            wp.copy(vertices, sc.as_complex(polygon, device))
            wp.copy(points, sc.as_complex(queries, device))
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(batch.status.numpy(), success)
            np.testing.assert_array_equal(table.data.valid.numpy(), success)
            np.testing.assert_array_equal(valid.numpy(), success)
            if success:
                np.testing.assert_array_less(residual.numpy()[0], 1e-8)
                np.testing.assert_array_less(residual.numpy()[1], 1.1e-10)
            else:
                np.testing.assert_array_equal(np.isnan(sc.to_numpy(preimages)), True)


@wp.kernel
def _differentiable_kernel(
    table: sc.RectCauchyData, points: wp.array[wp.vec2d], refined: bool, result: wp.array[wp.vec2d]
):
    i = wp.tid()
    if refined:
        z, _ok = sc.rect_cauchy_refined(table, points[i])
        result[i] = z
    else:
        estimate, _accepted = sc.rect_cauchy_inverse(table, points[i])
        result[i] = estimate


@pytest.mark.parametrize("device", wp.get_devices())
def test_rect_cauchy_gradients(device):
    """Differentiate the actual approximation and the refined map at regular points."""
    mapping = sc.RectMap(sc.Polygon([0, 2, 1.5 + 1j, 1j], device=device), [1, 2, 3, 4], 1e-10)
    table = sc.RectCauchy(mapping, order=4)
    targets = np.array([1.39 + 0.89j, 0.3 + 0.4j, 2 + 2j, 2 + 2j])
    weights = np.array([0.37 + 0.51j, -1.1 + 0.7j, 0.3j, 0.0j])
    points = sc.as_complex(targets, device)
    points.requires_grad = True
    result = wp.empty_like(points, requires_grad=True)
    values = []

    def query(refined):
        wp.launch(
            _differentiable_kernel, points.size, inputs=[table.data, points, refined], outputs=[result], device=device
        )

    for refined in (False, True):
        wp.copy(points, sc.as_complex(targets, device))
        points.grad.zero_()
        with wp.Tape() as tape:
            query(refined)
        values.append(sc.to_numpy(result)[:2].copy())
        tape.backward(grads={result: sc.as_complex(weights, device)})
        actual = sc.to_numpy(points.grad).copy()
        np.testing.assert_equal(np.isnan(actual[2]), True)
        np.testing.assert_equal(actual[3], 0)
        expected = np.zeros(2, complex)
        step = 1e-6
        for direction in (1.0, 1j):
            for sign in (1, -1):
                wp.copy(points, sc.as_complex(targets + sign * direction * step, device))
                query(refined)
                value = sc.to_numpy(result)[:2]
                expected += direction * sign * np.real(value * weights[:2].conj()) / (2 * step)
        np.testing.assert_allclose(actual[:2], expected, atol=2e-7, rtol=2e-7)
    # The low quadrature order makes a direct solve in place of the
    # approximation or an omitted Newton correction observable.
    np.testing.assert_array_less(1e-7, np.max(np.abs(values[0] - values[1])))
    np.testing.assert_allclose(mapping.eval(values[1]), targets[:2], atol=1.1e-12, rtol=0)


def test_cauchy_validation():
    """Reject non-rectangle parameters, invalid orders and unbounded targets."""
    with pytest.raises(TypeError, match="RectMap"):
        sc.RectCauchy(None)
    with pytest.raises(ValueError, match="rectangle"):
        sc.RectCauchy(sc.StripData())
    polygon = sc.Polygon([0, 1, 2, np.inf, 3 + 1j, 2 + 1j, 1j], [0.5, 1, 1, 0, 1, 1, 0.5], device="cpu")
    rect = sc.RectMap(polygon, (1, 3, 5, 7), 1e-10)
    with pytest.raises(ValueError, match="positive order"):
        sc.RectCauchy(rect, 0)
    with pytest.raises(ValueError, match="bounded"):
        sc.RectCauchy(rect)


@pytest.mark.parametrize("device", wp.get_devices())
def test_acute_corners(device):
    """Resolve nonzero displacements smaller than the default strip vertex tolerance."""
    w, corners, _ = problem(1, 0.1, straight=True)
    batch = sc.RectBatch([sc.as_complex(w, device)], [corners], order=8)
    np.testing.assert_array_equal(batch.solve(distributed=True, tol=1e-9, maxiter=100).numpy(), True)
    mapping = batch.maps[0]
    table = sc.RectCauchy(mapping, order=20)
    targets = np.array([x + 1j * y for x in (-0.997, 0.997) for y in (-0.9985, 0.9985)])
    points = sc.as_complex(targets, device)
    preimages, valid, residual = _outputs(points)
    wp.launch(_check_kernel, valid.shape, [mapping, table.data, points, preimages, valid, residual], device=device)
    np.testing.assert_array_equal(valid.numpy(), True)
    np.testing.assert_array_less(residual.numpy()[0], 1e-7)
    np.testing.assert_array_less(residual.numpy()[1], 1.1e-10)
    z = sc.to_numpy(preimages)[1]
    distance = np.min(abs(z[:, None] - sc.to_numpy(mapping.rect_z)), axis=1)
    np.testing.assert_array_less(0, distance)
    np.testing.assert_array_less(distance, 1e-3)


def test_corner_continuity():
    """Keep nonzero square displacements on both sides of the local integration cutoff."""
    square = [0, 1, 1 + 1j, 1j]
    corners = (1, 2, 3, 4)
    batch = sc.RectBatch([sc.as_complex(square, "cpu")], [corners], order=4)
    np.testing.assert_array_equal(batch.solve().numpy(), True)
    direct = sc.RectMap(sc.Polygon(square, device="cpu"), corners)
    for mapping, tolerance in [(batch.maps[0], 1.1e-6), (direct.data, 1.1e-10)]:
        table = sc.RectCauchy(mapping)
        points = sc.as_complex([1e-5 + 1e-5j, 3.16e-6 + 3.13e-4j, 3.16e-6 + 3.19e-4j], "cpu")
        preimages, valid, residual = _outputs(points)
        wp.launch(_check_kernel, valid.shape, [mapping, table.data, points, preimages, valid, residual], device="cpu")
        np.testing.assert_array_equal(valid.numpy(), True)
        np.testing.assert_array_less(residual.numpy()[1], tolerance)
