"""Exercise validated inverse interpolation from caller kernels."""

import math

import numpy as np
import pytest
import warp as wp

from warp_sc.canonical import DiskMap, HplMap, MapData
from warp_sc.core import Polygon, as_complex, scqdata, to_numpy
from warp_sc.lookup import DiskInverseData, DiskInverseTable, lookup_inverse, refine_inverse


@wp.kernel(enable_backward=False)
def _lookup_kernel(
    table: DiskInverseData,
    points: wp.array[wp.vec2d],
    tolerance: wp.float64,
    values: wp.array[wp.vec2d],
    errors: wp.array[wp.float64],
    accepted: wp.array[bool],
):
    i = wp.tid()
    z, error, ok = lookup_inverse(table, points[i], tolerance)
    values[i] = z
    errors[i] = error
    accepted[i] = ok


@wp.kernel(enable_backward=False)
def _refine_kernel(
    table: DiskInverseData,
    points: wp.array[wp.vec2d],
    values: wp.array[wp.vec2d],
    converged: wp.array[bool],
):
    i = wp.tid()
    z, ok = refine_inverse(table, points[i])
    values[i] = z
    converged[i] = ok


def _lookup(table, points, tolerance):
    device = table.data.grid.device
    w = as_complex(points, device)
    values = wp.empty_like(w)
    errors = wp.empty(len(w), dtype=wp.float64, device=device)
    accepted = wp.empty(len(w), dtype=bool, device=device)
    wp.launch(_lookup_kernel, len(w), [table.data, w, tolerance, values, errors, accepted], device=device)
    return to_numpy(values), errors.numpy(), accepted.numpy()


@pytest.mark.parametrize("device", wp.get_devices())
def test_lookup_tolerance(device):
    """Check interpolation separately from the error gate and exact Newton refinement."""
    mapping = DiskMap(Polygon([0, 1, 1 + 1j, 1j], device=device), tol=1e-12)
    table = DiskInverseTable(mapping, 8)
    points = np.array([0.444 + 0.388j, 0.312 + 0.274j, 0.03 + 0.02j, 1 + 1j, 2j])
    z, errors, accepted = _lookup(table, points, 1e-3)
    np.testing.assert_array_equal(accepted, [True, True, False, False, False])
    np.testing.assert_array_equal(np.isinf(errors), ~accepted)
    np.testing.assert_array_equal(np.isnan(z), ~accepted)
    reference = mapping.evalinv(points[:-1])
    np.testing.assert_allclose(z[:2], reference[:2], atol=1e-3, rtol=0)
    np.testing.assert_array_less(1e-9, np.abs(z[:2] - reference[:2]))
    rejected, same_errors, ok = _lookup(table, points[:2], errors[:2].min() / 2)
    np.testing.assert_array_equal(ok, [False, False])
    np.testing.assert_array_equal(same_errors, errors[:2])
    np.testing.assert_array_equal(np.isnan(rejected), [True, True])

    w = as_complex(points, device)
    values = wp.empty_like(w)
    converged = wp.empty(len(w), dtype=bool, device=device)
    wp.launch(_refine_kernel, len(w), [table.data, w, values, converged], device=device)
    np.testing.assert_array_equal(converged.numpy(), [True, True, True, True, False])
    np.testing.assert_allclose(to_numpy(values)[:-1], reference, atol=1e-11, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_probe_validation(device):
    """Recompute the reported error using a separate inverse solve at each probe."""
    mapping = DiskMap(Polygon([0, 1, 1 + 1j, 1j], device=device), tol=1e-12)
    table = DiskInverseTable(mapping, 8)
    center = (3.5 + 3.5j) / 8
    probes = center + np.array([0, -1, 1, -1j, 1j]) / 16
    z, _, accepted = _lookup(table, probes, 1e-2)
    np.testing.assert_array_equal(accepted, True)
    actual = np.abs(z - mapping.evalinv(probes))
    np.testing.assert_allclose(table.data.errors.numpy()[3, 3], actual.max(), atol=1e-11, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_large_regular_polygon(device):
    """Build from solved MapData for a regular 128-gon with a known normalization."""
    n = 128
    # Integrating (1-z^n)^(-2/n) from zero to one gives the beta
    # function B(1/n,1-2/n)/n. This fixes the scale for unit circumradius.
    c = math.gamma(1 - 1 / n) / (math.gamma(1 + 1 / n) * math.gamma(1 - 2 / n))
    vertices = np.exp(2j * np.pi * np.arange(n) / n)
    beta = np.full(n, -2 / n)
    m = MapData()
    m.kind = DiskMap.kind
    m.w = as_complex(vertices, device)
    m.z = as_complex(vertices, device)
    m.beta = wp.array(beta, dtype=wp.float64, device=device)
    m.c = as_complex([c], device)
    m.q = scqdata(beta, 10, device)
    m.tol = 1e-10
    table = DiskInverseTable(m, 8)
    w = 0.4 * np.exp(2j * np.pi * np.arange(32) / 32)
    z, _, ok = _lookup(table, w, 1e-6)
    np.testing.assert_array_equal(ok, True)
    # Terms beyond the linear term are O(z^(n+1)) near the center.
    np.testing.assert_allclose(z, w / c, atol=1e-6, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_reject_invalid_maps(device):
    """Reject nonconvex targets, incompatible domains and invalid grid sizes."""
    shape = Polygon([1j, -1 + 1j, -1 - 1j, 1 - 1j, 1, 0], device=device)
    with pytest.raises(ValueError, match="convex"):
        DiskInverseTable(DiskMap(shape), 8)
    square = Polygon([0, 1, 1 + 1j, 1j], device=device)
    with pytest.raises(ValueError, match="disk maps"):
        DiskInverseTable(HplMap(square).data, 8)
    with pytest.raises(ValueError, match="three cells"):
        DiskInverseTable(DiskMap(square), 0)
    malformed = MapData()
    malformed.w = as_complex(square.vertex, device)
    with pytest.raises(ValueError, match="quadrature"):
        DiskInverseTable(malformed, 8)


@pytest.mark.parametrize("gpu", wp.get_cuda_devices())
def test_lookup_capture(gpu):
    """Replay the same CUDA graph after changing the lookup coordinates."""
    mapping = DiskMap(Polygon([0, 1, 1 + 1j, 1j], device=gpu))
    table = DiskInverseTable(mapping, 8)
    points = as_complex([0.25 + 0.25j], gpu)
    values = wp.empty_like(points)
    errors = wp.empty(1, dtype=wp.float64, device=gpu)
    accepted = wp.empty(1, dtype=bool, device=gpu)
    args = [table.data, points, 1e-3, values, errors, accepted]
    wp.launch(_lookup_kernel, 1, args, device=gpu)
    with wp.ScopedCapture(device=gpu) as capture:
        wp.launch(_lookup_kernel, 1, args, device=gpu)
    for point in [0.33 + 0.41j, 0.67 + 0.84j]:
        wp.copy(points, as_complex([point], gpu))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(accepted.numpy(), [True])
        np.testing.assert_allclose(to_numpy(values), mapping.evalinv([point]), atol=1e-3, rtol=0)
