"""Exercise half-plane and exterior solves in user tiles and distributed grids."""

import numpy as np
import pytest
import warp as wp

from warp_sc.canonical import ExterMap, HplMap, _accuracy, _query, forward_map, inverse_map
from warp_sc.canonical_batch import CanonicalWork, ExterBatch, HplBatch, tile_solve_canonical
from warp_sc.core import C, D, Polygon, as_complex, to_numpy

from .golden import cases


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("batch_type, fixture", [(HplBatch, "hplmap_class"), (ExterBatch, "extermap_class")])
@pytest.mark.parametrize("distributed", [False, True])
def test_reference(device, batch_type, fixture, distributed):
    """Match normalized parameters, queries, derivatives and accuracy in every class fixture."""
    reference = list(cases(fixture, "cases_eval"))
    vertices = [as_complex(x["w"], device) for x, *_ in reference]
    batch = batch_type(vertices, order=12)
    np.testing.assert_array_equal(batch.solve(1e-12, 160, distributed=distributed).numpy(), True)
    report = batch.diagnostics.numpy()
    np.testing.assert_array_equal(report["code"], 0)
    np.testing.assert_array_less(report["error"], 1.01e-12)
    np.testing.assert_array_less(0, report["min_gap"])
    if batch_type == ExterBatch:
        np.testing.assert_array_less(report["closure"], 1.01e-12)
    maps = {}
    for m, (x, _, tol, desc) in zip(batch.maps, reference, strict=True):
        maps[desc.split(" / ")[1]] = m
        np.testing.assert_allclose(to_numpy(m.z), x["z"], rtol=0, atol=tol)
        np.testing.assert_allclose(to_numpy(m.c), x["c"], rtol=0, atol=tol)
        np.testing.assert_allclose(m.q.numpy(), x["qdat"], rtol=0, atol=tol)
    for x, y, tol, desc in cases(fixture):
        m = maps[desc.split(" / ")[1]]
        key = next(iter(y))
        if key == "acc":
            errors = wp.zeros(m.z.size, dtype=D, device=device)
            wp.launch(_accuracy, m.z.size, inputs=[m, errors], device=device)
            actual = errors.numpy().max()
        else:
            mode = {"wp": 0, "zp": 1, "fp": 2}[key]
            points = as_complex(x["wp" if mode == 1 else "zp"], device)
            out = wp.empty_like(points)
            status = wp.empty(points.size, dtype=bool, device=device)
            wp.launch(_query, points.size, inputs=[m, points, mode, out, status], device=device)
            if mode == 1:
                np.testing.assert_array_equal(status.numpy(), True)
            actual = to_numpy(out)
        np.testing.assert_allclose(actual, y[key], rtol=0, atol=tol, err_msg=desc)


@wp.kernel(enable_backward=False)
def _pipeline_kernel(
    works: wp.array[CanonicalWork], status: wp.array[bool], z: wp.array[C], out: wp.array[C], fused: bool
):
    instance, lane = wp.tid()
    work = works[instance]
    success = False
    if fused:
        success = tile_solve_canonical(work, lane, D(1e-11), 96)
    else:
        success = status[instance]
    for i in range(lane, z.shape[0], wp.block_dim()):
        out[i] = C(D(wp.nan), D(wp.nan))
        if success:
            w = forward_map(work.data, z[i])
            back, valid = inverse_map(work.data, w)
            if valid:
                out[i] = w
                out[i + z.shape[0]] = back


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("batch_type, direct", [(ExterBatch, ExterMap), (HplBatch, HplMap)])
@pytest.mark.parametrize("distributed", [False, True])
def test_pipeline(device, batch_type, direct, distributed):
    """Replay changed shapes and a failed solve between successful round trips."""
    vertices = np.array([0, 1, 1 + 1j, 1j])
    changed = np.array([0, 1.2, 1.3 + 1.1j, 0.1 + 0.9j])
    polygon = as_complex(vertices, device)
    batch = batch_type([polygon])
    queries = np.array([0.2 + 0.4j, -0.4 + 0.55j, 0.5 + 0.5j])
    z = as_complex(queries, device)
    out = wp.empty(2 * z.size, dtype=C, device=device)

    def launch():
        if distributed:
            batch.solve(1e-11, 96, distributed=True)
        wp.launch_tiled(
            _pipeline_kernel,
            dim=1,
            inputs=[batch.work, batch.status, z, out, not distributed],
            block_dim=128,
            device=device,
        )

    launch()
    if device.is_cuda:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            launch()
    for points, valid in [(changed, True), (vertices[::-1], False), (vertices, True)]:
        wp.copy(polygon, as_complex(points, device))
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            launch()
        np.testing.assert_equal(batch.diagnostics.numpy()["code"][0] == 0, valid)
        if valid:
            expected = direct(Polygon(points, device=device), tol=1e-12).eval(queries)
            np.testing.assert_allclose(to_numpy(out)[: z.size], expected, atol=2e-9, rtol=0)
            np.testing.assert_allclose(to_numpy(out)[z.size :], queries, atol=1e-9, rtol=0)
        else:
            np.testing.assert_array_equal(np.isnan(to_numpy(out)[: z.size]), True)
            np.testing.assert_array_equal(np.isnan(to_numpy(batch.maps[0].c)), True)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("batch_type", [ExterBatch, HplBatch])
def test_rejections(device, batch_type):
    """Isolate failed instances and avoid reusing a stale multiplier."""
    valid = [0, 1, 1 + 1j, 1j]
    invalid = [[0, 0, 1j], [0, 1, np.inf, 1j], [0, 1, 1j, 0], [0, 1, 1 + 1j, 2j]]
    batch = batch_type([as_complex(v, device) for v in [valid, *invalid]])
    for distributed in (False, True):
        np.testing.assert_array_equal(
            batch.solve(maxiter=1, distributed=distributed).numpy(), [True, False, False, False, False]
        )
        for m in batch.maps[1:]:
            np.testing.assert_array_equal(np.isnan(to_numpy(m.c)), True)
        np.testing.assert_equal(batch.diagnostics.numpy()["code"][-1], 2)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("batch_type", [HplBatch, ExterBatch])
def test_distributed_edges_and_crowding(device, batch_type):
    """Integrate all edges independently and reject gaps below the vertex snap distance."""
    t = np.exp(2j * np.pi * np.arange(1, 151) / 150)
    batch = batch_type([as_complex(t + 0.03 * t**3, device)])
    np.testing.assert_array_equal(batch.solve(1e-9, 64, distributed=True).numpy(), True)
    errors = wp.zeros(len(t), dtype=D, device=device)
    wp.launch(_accuracy, len(t), inputs=[batch.maps[0], errors], device=device)
    np.testing.assert_array_less(errors.numpy(), 1e-9)
    # At order four, vertex detection snaps within 1e-4. A regular
    # 256-gon crowds half-plane prevertices near the origin. A tiny
    # exterior side crowds the corresponding initial disk pair.
    if batch_type == HplBatch:
        crowded = np.exp(2j * np.pi * np.arange(1, 257) / 256)
    else:
        crowded = [0, 1e-9, 1 + 1j, 1j]
    coarse = batch_type([as_complex(crowded, device)], order=4)
    np.testing.assert_array_equal(coarse.solve(1e-5, 2, distributed=True).numpy(), False)
    report = coarse.diagnostics.numpy()[0]
    np.testing.assert_equal(report["code"], 3)
    np.testing.assert_array_less(0, report["min_gap"])
    np.testing.assert_array_less(report["min_gap"], 2e-4)
    np.testing.assert_array_equal(np.isnan(to_numpy(coarse.maps[0].c)), True)
