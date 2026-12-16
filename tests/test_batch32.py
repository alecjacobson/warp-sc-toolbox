"""Validate native FP32 disk solves, conditioning diagnostics and promotion."""

import numpy as np
import pytest
import warp as wp

from warp_sc.batch import DiskBatch
from warp_sc.batch32 import DiskBatch32, DiskStatus32, DiskWork32, tile_solve_disk32
from warp_sc.canonical import MapData, _accuracy, forward_map, inverse_map
from warp_sc.core import as_complex, to_numpy
from warp_sc.single import inverse_map_mixed

_SQUARE = np.array([0, 1, 1 + 1j, 1j])
_ELBOW = np.array([0, 2, 2 + 1j, 1 + 1j, 1 + 2j, 2j])


def _polygon(vertices, device):
    points = np.ascontiguousarray(vertices, dtype=np.complex64).view(np.float32).reshape(-1, 2)
    return wp.array(points, dtype=wp.vec2f, device=device)


def _smooth(n):
    t = np.exp(2j * np.pi * np.arange(n) / n)
    return t + 0.03 * t**3


@wp.kernel(enable_backward=False)
def _caller_kernel(works: wp.array[DiskWork32], codes: wp.array[int]):
    i, lane = wp.tid()
    code = tile_solve_disk32(works[i], lane, 5.0e-5, 100)
    votes = wp.tile_sum(wp.tile(int(code == DiskStatus32.OK)))[0]
    if lane == 0:
        codes[i] = wp.where(votes == 0 or votes == wp.block_dim(), code, -1)


@wp.kernel(enable_backward=False)
def _query_kernel(data: MapData, ready: wp.array[bool], z: wp.array[wp.vec2d]):
    if ready[0]:
        center = wp.vec2f((data.w[0] + data.w[2]) * wp.float64(0.5))
        origin, valid = inverse_map_mixed(data, center)
        sample = wp.vec2d(wp.float64(0.25), wp.float64(-0.4))
        point, ok = inverse_map(data, forward_map(data, sample))
        if valid and ok:
            z[0] = wp.vec2d(origin)
            z[1] = point
            return
    z[0] = wp.vec2d(wp.float64(wp.nan), wp.float64(wp.nan))
    z[1] = z[0]


@pytest.mark.parametrize("device", wp.get_devices())
def test_native_parameters(device):
    """Check every complex edge by independent FP64 quadrature through the disk center."""
    polygons = [_SQUARE, _ELBOW, [0, 3, 3 + 1j, 1j], _smooth(257)]
    batch = DiskBatch32([_polygon(w, device) for w in polygons])
    dest = DiskBatch([wp.empty(len(w), dtype=wp.vec2d, device=device) for w in polygons], order=12)
    np.testing.assert_array_equal(batch.solve().numpy(), DiskStatus32.OK)
    np.testing.assert_array_equal(batch.promote(dest).numpy(), True)
    np.testing.assert_allclose(to_numpy(dest.maps[0].z), [1j, -1, -1j, 1], atol=1.0e-7)
    for work, data, w in zip(batch.diagnostics, dest.maps, polygons, strict=True):
        np.testing.assert_equal(work.data.z.dtype, wp.vec2f)
        np.testing.assert_equal(work.data.beta.dtype, wp.float32)
        np.testing.assert_array_less(work.error.numpy(), 5.0e-5)
        np.testing.assert_array_less(work.quadrature_error.numpy(), 5.0e-5)
        np.testing.assert_array_less(0, work.min_gap.numpy())
        np.testing.assert_array_less(0, work.iterations.numpy())
        np.testing.assert_array_equal(to_numpy(data.w), np.asarray(w, np.complex64))
        np.testing.assert_array_equal(to_numpy(data.c), work.data.c.numpy().view(np.complex64).ravel())
        errors = wp.empty(len(w), dtype=wp.float64, device=device)
        wp.launch(_accuracy, len(w), inputs=[data, errors], device=device)
        vertices = to_numpy(data.w)
        lengths = np.abs(np.diff(vertices, append=vertices[0]))
        np.testing.assert_array_less(errors.numpy() / lengths, 6.0e-5)


@pytest.mark.parametrize("device", wp.get_devices())
def test_conditioning(device):
    """Reject noisy angles, unresolved gaps, failed quadrature and invalid input separately."""
    polygons = [
        _SQUARE[::-1],
        [0, 0, 1, 1j],
        _SQUARE + 1.0e5,
        [0, 1 + 1.0e-8j, 2, 2 + 1j, 1j],
        _smooth(10000),
        [0, 5, 5 + 1j, 1j],
        [0, 10, 10 + 1j, 1j],
    ]
    expected = [
        DiskStatus32.INVALID_POLYGON,
        DiskStatus32.UNRESOLVED_EDGE,
        DiskStatus32.ANGLE_NOISE,
        DiskStatus32.ANGLE_NOISE,
        DiskStatus32.ANGLE_NOISE,
        DiskStatus32.QUADRATURE,
        DiskStatus32.UNRESOLVED_GAP,
    ]
    batch = DiskBatch32([_polygon(w, device) for w in polygons])
    np.testing.assert_array_equal(batch.solve().numpy(), expected)
    for work in batch.diagnostics:
        np.testing.assert_array_equal(np.isnan(work.data.c.numpy()), True)
    np.testing.assert_array_less(5e-5, batch.diagnostics[2].angle_noise.numpy())
    np.testing.assert_array_less(5e-5, batch.diagnostics[4].angle_noise.numpy())
    np.testing.assert_array_less(5e-5, batch.diagnostics[5].quadrature_error.numpy())
    np.testing.assert_array_less(batch.diagnostics[6].min_gap.numpy(), 64 * np.finfo(np.float32).eps)


@pytest.mark.parametrize("device", wp.get_devices())
def test_subnormal_edge_norms(device):
    """Reject equal sides whose squared lengths underflow even when the ratio residual vanishes."""
    batch = DiskBatch32([_polygon(_SQUARE * scale, device) for scale in (8e-23, 2.0**-64, 2.0**-62)])
    np.testing.assert_array_equal(
        batch.solve().numpy(), [DiskStatus32.UNRESOLVED_EDGE, DiskStatus32.UNRESOLVED_EDGE, DiskStatus32.OK]
    )
    for work in batch.diagnostics[:2]:
        np.testing.assert_array_equal(work.iterations.numpy(), 0)
        np.testing.assert_array_equal(np.isnan(work.data.c.numpy()), True)


@pytest.mark.parametrize("device", wp.get_devices())
def test_caller_and_reuse(device):
    """Inhibit promotion of failed solves and clear stale results after a tighter tolerance."""
    batch = DiskBatch32([_polygon(v, device) for v in (_SQUARE, _ELBOW)])
    destination = DiskBatch([as_complex(v, device) for v in (_SQUARE, _ELBOW)])
    wp.launch_tiled(_caller_kernel, dim=2, inputs=[batch.work, batch.status], block_dim=32, device=device)
    np.testing.assert_array_equal(batch.status.numpy(), DiskStatus32.OK)
    np.testing.assert_array_equal(batch.promote(destination).numpy(), True)
    np.testing.assert_array_equal(batch.solve(maxiter=1).numpy(), [DiskStatus32.OK, DiskStatus32.ITERATION_LIMIT])
    np.testing.assert_array_equal(batch.promote(destination).numpy(), [True, False])
    np.testing.assert_array_equal(np.isnan(to_numpy(destination.maps[1].c)), True)
    np.testing.assert_array_equal(batch.solve(tol=1e-8).numpy(), DiskStatus32.TOLERANCE)
    for work in batch.diagnostics:
        np.testing.assert_array_equal(np.isnan(work.data.c.numpy()), True)
        np.testing.assert_array_equal(work.iterations.numpy(), 0)
        np.testing.assert_array_equal(work.error.numpy(), np.inf)


@pytest.mark.parametrize("device", wp.get_cuda_devices())
def test_graph_replay(device):
    """Replay a solve, conversion and point query with success, failure and recovery."""
    batch = DiskBatch32([_polygon(_SQUARE, device)])
    target = DiskBatch([wp.empty(4, dtype=wp.vec2d, device=device)])
    out = wp.empty(2, dtype=wp.vec2d, device=device)

    def pipeline():
        batch.solve()
        ready = batch.promote(target)
        wp.launch(_query_kernel, 1, inputs=[target.maps[0], ready, out], device=device)

    with wp.ScopedDevice(device):
        pipeline()
        with wp.ScopedCapture() as capture:
            pipeline()
        for polygon, ok in [(_SQUARE, True), (_SQUARE + 1e5, False), ((1 + 2j) * _SQUARE + 3, True)]:
            wp.copy(batch.maps[0].w, _polygon(polygon, device))
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(target.status.numpy(), ok)
            if ok:
                np.testing.assert_array_equal(to_numpy(target.maps[0].w), polygon)
                np.testing.assert_allclose(to_numpy(out), [0, 0.25 - 0.4j], rtol=0, atol=1e-6)
            else:
                np.testing.assert_array_equal(np.isnan(out.numpy()), True)


def test_host_validation():
    """Reject incompatible solver inputs and destination batches before launch."""
    with pytest.raises(TypeError, match="vec2f"):
        DiskBatch32([as_complex(_SQUARE, "cpu")])
    with pytest.raises(ValueError, match="at least three"):
        DiskBatch32([_polygon([0, 1], "cpu")])
    batch = DiskBatch32([_polygon(_SQUARE, "cpu")])
    with pytest.raises(ValueError, match="positive finite"):
        batch.solve(tol=np.nan)
    with pytest.raises(ValueError, match="block"):
        batch.solve(block_dim=1)
    with pytest.raises(ValueError, match="vertex counts"):
        batch.promote(DiskBatch([as_complex(_ELBOW, "cpu")]))
    repeated = DiskBatch32([_polygon(_SQUARE, "cpu")] * 2)
    with pytest.raises(ValueError, match="separate writable vertices"):
        repeated.promote(DiskBatch([as_complex(_SQUARE, "cpu")] * 2))
    storage = wp.empty(7, dtype=wp.vec2d, device="cpu")
    with pytest.raises(ValueError, match="separate writable vertices"):
        repeated.promote(DiskBatch([storage[:4], storage[3:]]))


@pytest.mark.parametrize("stride", [0, 8])
def test_overlapping_destination_vertices(stride):
    """Reject a single FP64 polygon whose successive vector writes would overlap."""
    storage = np.empty((4, 2), dtype=np.float64)
    view = np.lib.stride_tricks.as_strided(storage, shape=(4, 2), strides=(stride, 8))
    destination = DiskBatch([wp.array(view, dtype=wp.vec2d, copy=False, device="cpu")])
    batch = DiskBatch32([_polygon(_SQUARE, "cpu")])
    np.testing.assert_array_equal(batch.solve().numpy(), DiskStatus32.OK)
    with pytest.raises(ValueError, match="stride"):
        batch.promote(destination)


def test_promotion_source_alias():
    """Disallow overwriting a source polygon while permitting read-only sharing and adjacent outputs."""
    storage = np.zeros((12, 2), dtype=np.float64)
    source = storage[1:3].view(np.float32).reshape(4, 2)
    source[:] = _SQUARE.astype(np.complex64).view(np.float32).reshape(4, 2)
    vertices = wp.array(source, dtype=wp.vec2f, copy=False, device="cpu")
    destination = wp.array(storage, dtype=wp.vec2d, copy=False, device="cpu")
    batch = DiskBatch32([vertices, vertices])
    np.testing.assert_array_equal(batch.solve().numpy(), DiskStatus32.OK)
    # Exercise both orders of the input and output spans in the sweep.
    for first in (0, 2):
        target = DiskBatch([destination[first : first + 4], destination[7:11]])
        with pytest.raises(ValueError, match="source"):
            batch.promote(target)
    separate = DiskBatch([destination[3:7], destination[7:11]])
    np.testing.assert_array_equal(batch.promote(separate).numpy(), True)
    for m in separate.maps:
        np.testing.assert_array_equal(to_numpy(m.w), _SQUARE)
