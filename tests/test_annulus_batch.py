"""Exercise cooperative annulus solves and query pipelines."""

import numpy as np
import pytest
import warp as wp

from warp_sc import AnnulusBatch, AnnulusWork, tile_solve_annulus
from warp_sc.annulus import AnnulusMap, _evaluate, annulus_inverse_map, annulus_map
from warp_sc.core import C, D, Polygon, as_complex, to_numpy

from .golden import cases


def _query(data, points, operation):
    z = as_complex(points, data.vertex.device)
    out = wp.empty_like(z)
    wp.launch(_evaluate, z.size, inputs=[data, z, operation, out], device=z.device)
    return to_numpy(out)


@pytest.mark.parametrize("device", wp.get_devices())
def test_annulus_batch(device):
    """Check normalization, unequal boundary sizes, theta regimes and MATLAB queries."""
    ref, y, _, _ = next(cases("annulus_private", "cases_anneval"))
    square = np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])
    triangle = 0.5 * np.exp(1j * np.pi * (2 * np.arange(1, 4) / 3 + 0.75))
    root = np.sqrt(2)
    shapes = [
        (ref["wOuter"], ref["wInner"]),
        (square, triangle),
        (square, 0.75 * square),
        (-(1 + root) * square, root * np.array([1, 1j, -1, -1j])),
    ]
    batch = AnnulusBatch([(as_complex(outer, device), as_complex(inner, device)) for outer, inner in shapes])
    np.testing.assert_array_equal(batch.solve().numpy(), True)
    report = batch.diagnostics.numpy()
    np.testing.assert_array_equal(report["code"], 0)
    np.testing.assert_array_less(report["error"], 1e-10)
    np.testing.assert_array_less(0, report["min_gap"])
    for data, (outer, inner) in zip(batch.maps, shapes, strict=True):
        prevertices = to_numpy(data.prevertex)
        u = data.theta.numpy()["u"][0]
        np.testing.assert_equal(prevertices[len(outer) - 1], 1.0)
        np.testing.assert_allclose(np.abs(prevertices[: len(outer)]), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(np.abs(prevertices[len(outer) :]), u, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(_query(data, prevertices, 0), np.concatenate([outer, inner]))
        z = (1 + u) / 2 * np.exp(1j * np.array([0.27, 2.7, 4.3]))
        np.testing.assert_allclose(_query(data, _query(data, z, 0), 1), z, atol=2e-8, rtol=0)
    # Newton converges more tightly than the exported Broyden solve.
    np.testing.assert_allclose(_query(batch.maps[0], ref["zp"], 0), y["wp"], atol=2e-9, rtol=0)
    x, y, tol, _ = next(cases("annulus_private", "cases_annevalinv"))
    np.testing.assert_allclose(_query(batch.maps[0], x["wp"], 1), y["zp"], atol=tol, rtol=0)


@wp.kernel(enable_backward=False)
def _pipeline_kernel(works: wp.array[AnnulusWork], status: wp.array[bool], z: wp.array[C], out: wp.array[C]):
    b, lane = wp.tid()
    ok = tile_solve_annulus(works[b], lane, D(1e-10), 40)
    if lane == 0:
        status[b] = ok
    for j in range(lane, z.shape[0], wp.block_dim()):
        if ok:
            w = annulus_map(works[b].data, z[j])
            out[j] = w
            out[j + z.shape[0]] = annulus_inverse_map(works[b].data, w)
        else:
            out[j] = C(D(wp.nan), D(wp.nan))


@pytest.mark.parametrize("device", wp.get_devices())
def test_annulus_replay(device):
    """Replay a fused solve and query after changing geometry, failing and recovering."""
    vertices = np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])
    hole = 0.5 * vertices
    changed = 0.45 * vertices + np.array([0.1, 0.11, 0.075 + 0.08j, 0.09j])
    outer, inner = as_complex(vertices, device), as_complex(hole, device)
    batch = AnnulusBatch([(outer, inner)])
    points = np.array([0.71j, -0.82, 0.6 + 0.3j])
    z = as_complex(points, device)
    out = wp.empty(2 * z.size, dtype=C, device=device)

    def launch():
        wp.launch_tiled(
            _pipeline_kernel, dim=1, inputs=[batch.work, batch.status, z, out], block_dim=128, device=device
        )

    launch()
    if device.is_cuda:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            launch()
    for polygon, valid in [(changed, True), (hole[::-1], False), (hole, True)]:
        wp.copy(inner, as_complex(polygon, device))
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            launch()
        np.testing.assert_equal(batch.status.numpy()[0], valid)
        if valid:
            direct = AnnulusMap(Polygon(vertices, device=device), Polygon(polygon, device=device))
            np.testing.assert_allclose(to_numpy(out)[: z.size], direct.eval(points), atol=2e-8, rtol=0)
            np.testing.assert_allclose(to_numpy(out)[z.size :], points, atol=2e-8, rtol=0)
        else:
            np.testing.assert_array_equal(np.isnan(to_numpy(out)[: z.size]), True)
            np.testing.assert_equal(np.isnan(batch.maps[0].theta.numpy()["u"][0]), True)


@pytest.mark.parametrize("device", wp.get_devices())
def test_annulus_rejections(device):
    """Reject non-nested or degenerate contours and distinguish exhausted iteration budgets."""
    vertices = np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])
    hole = 0.5 * vertices
    outer = as_complex(vertices, device)
    invalid = [hole[::-1], hole + 0.5, hole + 1, hole + 4, [0, 0, 1j], [0, 0.1, np.inf, 0.1j]]
    batch = AnnulusBatch([(outer, as_complex(shape, device)) for shape in [hole, *invalid]])
    np.testing.assert_array_equal(batch.solve(maxiter=1).numpy(), False)
    np.testing.assert_array_equal(batch.diagnostics.numpy()["code"], [2] + [1] * len(invalid))
    np.testing.assert_array_equal(batch.solve().numpy(), [True] + [False] * len(invalid))
    for data in batch.maps[1:]:
        np.testing.assert_array_equal(np.isnan(data.theta.numpy()["c"]), True)
    with pytest.raises(ValueError, match="positive"):
        batch.solve(tol=float("nan"))
    with pytest.raises(ValueError, match="three vertices"):
        AnnulusBatch([(outer, as_complex([1, 2], device))])
