"""Exercise tiled and grid-wide disk solvers, including user-kernel capture."""

import numpy as np
import pytest
import warp as wp

import warp_sc as sc
from examples.device import pipeline, inverse_kernel


@wp.kernel(enable_backward=False)
def _roundtrip_kernel(m: sc.MapData, x: wp.array[wp.vec2d], out: wp.array[wp.vec2d]):
    i = wp.tid()
    z, ok = sc.inverse_map(m, sc.forward_map(m, x[i]))
    if ok:
        out[i] = z
    else:
        out[i] = wp.vec2d(wp.float64(wp.nan), wp.float64(wp.nan))


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("distributed", [True, False])
def test_batch(device, distributed):
    """Converge on different sizes and reject clockwise, degenerate or unconverged instances."""
    t = np.exp(2j * np.pi * np.arange(1, 151) / 150)
    elbow = [0, 2, 2 + 1j, 1 + 1j, 1 + 2j, 2j]
    square = [0, 1, 1 + 1j, 1j]
    vertices = [sc.as_complex(v, device) for v in [square, elbow, t + 0.03 * t**3, square[::-1], [0, 0, 1, 1j]]]
    b = sc.DiskBatch(vertices)
    np.testing.assert_array_equal(
        b.solve(maxiter=1, distributed=distributed).numpy(), [True, False, False, False, False]
    )
    np.testing.assert_array_equal(b.solve(distributed=distributed).numpy(), [True, True, True, False, False])
    actual = sc.to_numpy(b.maps[0].z)
    np.testing.assert_allclose(actual, [1j, -1, -1j, 1], atol=1.0e-14)
    for m in b.maps[3:]:
        np.testing.assert_array_equal(np.isnan(sc.to_numpy(m.c)), True)
    z = sc.as_complex([0, 0.1 + 0.2j, -0.7j, 0.9], device)
    out = wp.empty_like(z)
    for m in b.maps[:3]:
        wp.launch(_roundtrip_kernel, z.size, inputs=[m, z, out], device=device)
        np.testing.assert_allclose(sc.to_numpy(out), sc.to_numpy(z), rtol=0, atol=1.0e-7)
    # Independent straight-side consistency check with a different integration path.
    m = sc.DiskMap.__new__(sc.DiskMap)
    m.data = b.maps[1]
    m._error = None
    np.testing.assert_array_less(m.accuracy(), 2.0e-8)


@pytest.mark.parametrize("device", wp.get_cuda_devices())
@pytest.mark.parametrize("distributed", [True, False])
def test_solve_inverse_graph(device, distributed):
    """Replay both stages after overwriting input vertices, including a failed solve."""
    w = np.array([0, 1, 1 + 1j, 1j], dtype=complex)
    batch = sc.DiskBatch([sc.as_complex(w, device)])
    points = sc.as_complex([0.5 + 0.5j, 0.25 + 0.6j], device).reshape((1, 2))
    out = wp.empty_like(points)
    valid = wp.empty(points.shape, dtype=bool, device=device)

    def run():
        if distributed:
            batch.solve(distributed=True, maxiter=64)
            wp.launch(
                inverse_kernel, points.shape, inputs=[batch.work, batch.status, points, out, valid], device=device
            )
        else:
            pipeline(batch, points, out, valid)

    with wp.ScopedDevice(device):
        run()
        with wp.ScopedCapture() as capture:
            run()
        for poly, ok in [(w, True), (w[::-1], False), (1.5 * w - 0.25 - 0.25j, True), (w, True)]:
            wp.copy(batch.maps[0].w, sc.as_complex(poly, device))
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(valid.numpy(), ok)
            if ok:
                expected = sc.DiskMap(sc.Polygon(poly, device=device), tol=1.0e-10).evalinv(sc.to_numpy(points))
                np.testing.assert_allclose(sc.to_numpy(out), expected, atol=1.0e-9, rtol=0)
            else:
                np.testing.assert_array_equal(np.isnan(sc.to_numpy(out)), True)
