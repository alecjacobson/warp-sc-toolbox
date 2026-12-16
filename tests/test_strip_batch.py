"""Check cooperative strip and rectangle solves and queries."""

import numpy as np
import pytest
import warp as wp

from warp_sc import RectBatch, StripBatch, StripWork, tile_solve_strip
from warp_sc.core import C, D, Polygon, as_complex, to_numpy
from warp_sc.strip import (
    RectMap,
    StripMap,
    _accuracy,
    _query,
    rect_inverse,
    rect_map,
    strip_inverse,
    strip_map,
)

from .golden import cases


def _evaluate(m, points, operation=0):
    device = m.w.device
    x = as_complex(points, device)
    out = wp.empty_like(x)
    ok = wp.empty(x.size, dtype=bool, device=device)
    wp.launch(_query, x.size, inputs=[m, x, operation, out, ok], device=device)
    if operation == 1:
        np.testing.assert_array_equal(ok.numpy(), True)
    return to_numpy(out)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize(
    "batch_type,name,group,label",
    [
        (StripBatch, "stripmap", "cases_stparam", "ends"),
        (RectBatch, "rectmap", "cases_rparam", "corners"),
    ],
)
def test_batch_goldens(device, distributed, batch_type, name, group, label):
    """Match MATLAB parameters and native query results for two polygons solved in one batch."""
    records = list(cases(name + "_private", group))
    vertices = [as_complex(x["w"], device) for x, *_ in records]
    indices = [x[label] for x, *_ in records]
    batch = batch_type(vertices, indices)
    np.testing.assert_array_equal(batch.solve(1e-12, 180, distributed=distributed).numpy(), True)
    report = batch.diagnostics.numpy()
    np.testing.assert_array_equal(report["code"], 0)
    np.testing.assert_array_less(report["error"], 1e-12)
    np.testing.assert_array_less(0, report["min_gap"])

    solved = {}
    for m, (_, y, tol, desc) in zip(batch.maps, records, strict=True):
        solved[desc.split(" / ", 1)[1]] = m
        np.testing.assert_allclose(to_numpy(m.rect_z if m.rectangle else m.z), y["z"], atol=tol, rtol=0)
        np.testing.assert_allclose(to_numpy(m.constant), y["c"], atol=tol, rtol=0)
        np.testing.assert_allclose(m.qdat.numpy(), y["qdat"], atol=tol, rtol=0)
        if m.rectangle:
            np.testing.assert_allclose(m.periods.numpy()[0, 0], y["L"], atol=tol, rtol=0)
    for x, y, tol, desc in cases(name + "_class"):
        m = solved[desc.split(" / ", 1)[1]]
        key = next(iter(y))
        if key == "acc":
            result = wp.empty(1, dtype=D, device=device)
            wp.launch(_accuracy, 1, inputs=[m, result], device=device)
            actual = result.numpy()
        else:
            operation = {"wp": 0, "zp": 1, "fp": 2}[key]
            actual = _evaluate(m, x["wp" if operation == 1 else "zp"], operation)
        np.testing.assert_allclose(actual, y[key], atol=tol, rtol=0, err_msg=desc)


@pytest.mark.parametrize("device", wp.get_devices())
def test_strip_short_sides(device):
    """Follow the direct end rotation and midpoint insertions on short strip boundaries."""
    polygons = [np.exp(2j * np.pi * np.arange(n) / n) for n in (3, 4, 6)]
    labels = [(2, 3), (3, 1), (2, 3)]
    batch = StripBatch([as_complex(v, device) for v in polygons], labels)
    np.testing.assert_array_equal(batch.solve(1e-10, 180).numpy(), True)
    points = [0.5j, 0.7 + 0.3j, -0.5 + 0.45j]
    for m, v, ends in zip(batch.maps, polygons, labels, strict=True):
        direct = StripMap(Polygon(v, device=device), ends, 1e-10)
        np.testing.assert_allclose(to_numpy(m.w), direct.polygon.vertex, atol=1e-14, rtol=0)
        np.testing.assert_allclose(to_numpy(m.z), direct.prevertex, atol=1e-8, rtol=0)
        np.testing.assert_allclose(_evaluate(m, points), direct.eval(points), atol=1e-8, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_wrap_rectangle(device):
    """Rotate the first corner and traverse the two strip ends on a symmetric polygon."""
    vertices = np.exp(2j * np.pi * np.arange(8) / 8)
    labels = (6, 8, 2, 4)
    batch = RectBatch([as_complex(vertices, device)], [labels])
    np.testing.assert_array_equal(batch.solve(1e-10).numpy(), True)
    m = batch.maps[0]
    direct = RectMap(Polygon(vertices, device=device), labels, 1e-10)
    np.testing.assert_allclose(to_numpy(m.w), direct.polygon.vertex, atol=1e-14, rtol=0)
    np.testing.assert_allclose(to_numpy(m.rect_z), direct.prevertex, atol=1e-8, rtol=0)
    points = [0.5j, 0.7 + 1.3j, -0.5 + 0.45j]
    np.testing.assert_allclose(_evaluate(m, points), direct.eval(points), atol=1e-8, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_large_rectangle(device):
    """Distribute disk quadrature and normalize a rectangle with multiple vertices per lane."""
    t = np.exp(2j * np.pi * np.arange(132) / 132)
    vertices = t + 0.03 * t**3
    batch = RectBatch([as_complex(vertices, device)], [(1, 34, 67, 100)])
    np.testing.assert_array_equal(batch.solve(1e-9, 48, block_dim=32, distributed=True).numpy(), True)
    m = batch.maps[0]
    points = [0.5j, 0.7 + 1.3j, -0.5 + 0.45j]
    np.testing.assert_allclose(_evaluate(m, _evaluate(m, points), 1), points, atol=1e-9, rtol=0)
    heights = np.diff(to_numpy(m.rect_z)[:34].imag)
    np.testing.assert_array_less(0, heights)


@pytest.mark.parametrize("device", wp.get_devices())
def test_long_rectangle_end_midpoints(device):
    """Preserve symmetry at both strip infinities on a long rectangle."""
    x = np.linspace(-1, 1, 49)
    half = 0.1 + 0.2 * x**2
    boundary = np.r_[x - 1j * half, 1, (x + 1j * half)[::-1], -1]
    batch = RectBatch([as_complex(boundary, device)], [(1, 49, 51, 99)], order=8)
    np.testing.assert_array_equal(batch.solve(tol=1e-9, distributed=True).numpy(), True)
    mapping = batch.maps[0]
    height = mapping.periods.numpy()[0, 2]
    np.testing.assert_allclose(to_numpy(mapping.rect_z)[[49, 99]], [1j * height, 0], atol=1e-9, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("distributed", [False, True])
def test_rectangle_strip_crowding(device, distributed):
    """Reject a resolved rectangle edge whose strip images snap to the same vertex."""
    vertices = as_complex([0, 0.005, 1, 1 + 1j, 1j], device)
    batch = RectBatch([vertices], [(1, 3, 4, 5)], order=4)
    solved = batch.solve(tol=1e-5, maxiter=180, distributed=distributed)
    m = batch.maps[0]
    report = batch.diagnostics.numpy()[0]
    # The two strip images are closer than the evaluator's vertex tolerance,
    # even though every rectangle edge comfortably exceeds that tolerance.
    strip = to_numpy(m.z)
    np.testing.assert_array_less(abs(strip[1] - strip[0]), m.tol)
    np.testing.assert_array_less(2 * m.tol, report["min_gap"])
    np.testing.assert_array_equal(solved.numpy(), False)
    np.testing.assert_equal(report["code"], 3)
    np.testing.assert_array_equal(np.isnan(to_numpy(m.constant)), True)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("distributed", [False, True])
def test_batch_failures(device, distributed):
    """Distinguish invalid geometry and exhausted iterations and invalidate the multiplier."""
    v = np.array([4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j])
    polygons = [v, v[::-1], [0, 1, 1, 1j], [0, 1, np.inf, 1j]]
    batch = RectBatch([as_complex(p, device) for p in polygons], [(1, 2, 3, 4)] * 4)
    np.testing.assert_array_equal(batch.solve(maxiter=1, distributed=distributed).numpy(), False)
    np.testing.assert_array_equal(batch.diagnostics.numpy()["code"], [2, 1, 1, 1])
    for m in batch.maps:
        np.testing.assert_array_equal(np.isnan(to_numpy(m.constant)), True)
    with pytest.raises(ValueError, match="tolerance"):
        batch.solve(tol=np.nan)
    with pytest.raises(ValueError, match="block"):
        batch.solve(block_dim=3)
    with pytest.raises(ValueError, match="counterclockwise"):
        RectBatch([batch.maps[0].w], [(3, 5, 2, 4)])
    with pytest.raises(ValueError, match="one-based"):
        StripBatch([batch.maps[0].w], [(0, 2)])
    with pytest.raises(ValueError, match="one-based"):
        StripBatch([batch.maps[0].w], [(1, 2.5)])
    with pytest.raises(TypeError, match="vec2d"):
        StripBatch([wp.ones(4, dtype=D, device=device)], [(1, 3)])


@wp.func
def _roundtrip(work: StripWork, z: C):
    if work.data.rectangle:
        return rect_inverse(work.data, rect_map(work.data, z))
    return strip_inverse(work.data, strip_map(work.data, z))


@wp.kernel(enable_backward=False)
def _fused_kernel(works: wp.array[StripWork], z: wp.array[C], out: wp.array[C], ok: wp.array[bool]):
    instance, lane = wp.tid()
    work = works[instance]
    solved = tile_solve_strip(work, lane, D(1e-10), 120)
    if lane < z.shape[0]:
        out[lane] = C(D(wp.nan))
        ok[lane] = False
        if solved:
            recovered, valid = _roundtrip(work, z[lane])
            out[lane] = recovered
            ok[lane] = valid


@pytest.mark.parametrize("device", wp.get_cuda_devices())
@pytest.mark.parametrize("batch_type,labels", [(StripBatch, (1, 3)), (RectBatch, (1, 2, 3, 4))])
@pytest.mark.parametrize("distributed", [False, True])
def test_capture_batch(device, batch_type, labels, distributed):
    """Replay device solves with changing input buffers, including invalid and recovered polygons."""
    square = np.array([0, 1, 1 + 1j, 1j])
    vertices = as_complex(square, device)
    batch = batch_type([vertices], [labels])
    points = as_complex([0.5j, 0.4 + 0.6j, -0.1 + 0.2j], device)
    output = wp.empty_like(points)
    valid = wp.empty(points.size, dtype=bool, device=device)

    def launch():
        if distributed:
            batch.solve(1e-10, 120, distributed=True)
        else:
            wp.launch_tiled(
                _fused_kernel, dim=1, block_dim=64, inputs=[batch.work, points, output, valid], device=device
            )

    launch()
    with wp.ScopedCapture(device=device) as capture:
        launch()
    for v, success in ((square, True), (square[::-1], False), (square * 1.6 + 0.2j, True)):
        wp.copy(vertices, as_complex(v, device))
        wp.capture_launch(capture.graph)
        if distributed:
            np.testing.assert_array_equal(batch.status.numpy(), success)
        else:
            np.testing.assert_array_equal(valid.numpy(), success)
            if success:
                np.testing.assert_allclose(to_numpy(output), to_numpy(points), atol=1e-9, rtol=0)
            else:
                np.testing.assert_array_equal(np.isnan(to_numpy(output)), True)
        m = batch.maps[0]
        if success:
            direct = (RectMap if m.rectangle else StripMap)(Polygon(v, device=device), labels, 1e-10)
            np.testing.assert_allclose(_evaluate(m, to_numpy(points)), direct.eval(to_numpy(points)), atol=1e-8, rtol=0)
        else:
            np.testing.assert_array_equal(np.isnan(to_numpy(m.constant)), True)
