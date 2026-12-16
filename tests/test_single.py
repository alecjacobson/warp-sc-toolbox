"""Check mixed precision on regular and crowded canonical maps."""

import numpy as np
import pytest
import warp as wp

from tests.golden import cases
from warp_sc.canonical import DiskMap, ExterMap, HplMap, MapData
from warp_sc.core import Polygon, as_complex, scqdata
from warp_sc.single import derivative_mixed, forward_map_mixed, inverse_map_mixed

pytestmark = pytest.mark.parametrize("device", wp.get_devices())


@wp.kernel(enable_backward=False)
def _query_kernel(
    data: MapData,
    queries: wp.array[wp.vec2f],
    operation: int,
    values: wp.array[wp.vec2f],
    converged: wp.array[bool],
):
    i = wp.tid()
    if operation == 0:
        values[i] = forward_map_mixed(data, queries[i])
    elif operation == 1:
        point, ok = inverse_map_mixed(data, queries[i])
        values[i] = point
        converged[i] = ok
    else:
        values[i] = derivative_mixed(data, queries[i])


def _query(data, points, operation):
    device = data.z.device
    x = np.asarray(points, np.complex64).view(np.float32).reshape(-1, 2)
    queries = wp.array(x, dtype=wp.vec2f, device=device)
    values = wp.empty_like(queries)
    converged = wp.zeros(len(points), dtype=bool, device=device)
    wp.launch(_query_kernel, len(points), [data, queries, operation, values, converged], device=device)
    return values.numpy().view(np.complex64).ravel(), converged.numpy()


@pytest.mark.parametrize("name,family", [("disk", DiskMap), ("hpl", HplMap), ("exter", ExterMap)])
def test_mixed_precision_queries(device, name, family):
    """Check forward values, derivatives and inverse solves on every reference polygon."""
    for x, y, _, desc in cases(name + "map_class", "cases_eval"):
        mapping = family(Polygon(x["w"], 1 + x["beta"], device=device), 1e-12)
        w, _ = _query(mapping.data, x["zp"], 0)
        np.testing.assert_allclose(w, y["wp"], atol=2e-6, rtol=2e-6, err_msg=desc)
        derivative, _ = _query(mapping.data, x["zp"], 2)
        np.testing.assert_allclose(derivative, mapping.evaldiff(x["zp"]), atol=2e-6, rtol=2e-6, err_msg=desc)
        z, ok = _query(mapping.data, y["wp"], 1)
        np.testing.assert_array_equal(ok, True, err_msg=desc)
        np.testing.assert_allclose(z, x["zp"], atol=1e-5, rtol=1e-5, err_msg=desc)


def test_mixed_precision_domain(device):
    """Preserve domain guards, exact vertices, the exterior pole and inverse status."""
    square = Polygon([0, 1, 1 + 1j, 1j], device=device)
    disk = DiskMap(square)
    outside, _ = _query(disk.data, [1.1j], 0)
    np.testing.assert_equal(np.isnan(outside), [True])
    back, ok = _query(disk.data, [1 + 1j, 2 + 2j, np.nan], 1)
    np.testing.assert_array_equal(ok, [True, False, False])
    np.testing.assert_equal(back[0], np.complex64(disk.prevertex[2]))
    np.testing.assert_equal(np.isnan(back[1:]), [True, True])
    exterior = ExterMap(square)
    pole, _ = _query(exterior.data, [0j], 0)
    np.testing.assert_equal(np.isinf(pole), [True])
    origin, ok = _query(exterior.data, pole, 1)
    np.testing.assert_equal(ok, [True])
    np.testing.assert_equal(origin, [0j])


def test_sub_ulp_gap(device):
    """Retain the separation of prevertices that would coincide if downcast before subtraction."""
    data = MapData()
    data.kind = HplMap.kind
    z = np.array([-1, 0.5, 0.5 + 1e-8, 1, np.inf])
    beta = np.full(5, -0.4)
    data.z = as_complex(z, device)
    data.beta = wp.array(beta, dtype=wp.float64, device=device)
    data.c = as_complex([1], device)
    data.q = scqdata(beta[:-1], 8, device)
    point = np.complex64(0.5 + 1e-8j)
    actual, _ = _query(data, [point], 2)
    expected = np.exp(np.dot(beta[:-1], np.log(point - z[:-1])))
    np.testing.assert_equal(np.float32(z[1]), np.float32(z[2]))
    np.testing.assert_allclose(actual, [expected], rtol=2e-6, atol=0)


def test_factor_rounding(device):
    """Exercise FP32 factor logarithms independently of the FP32 output conversion."""
    data = MapData()
    data.kind = DiskMap.kind
    data.z = as_complex([1], device)
    data.beta = wp.array([-0.5], dtype=wp.float64, device=device)
    data.q = scqdata([-0.5], 8, device)
    data.c = as_complex([1.000000055], device)
    x = 2.0**-26
    # The length 1-x rounds to one in FP32 before the logarithm.
    expected = np.float32(1.000000055)
    full_precision = np.float32(1.000000055 / np.sqrt(1 - x))
    np.testing.assert_array_less(expected, full_precision)
    actual, _ = _query(data, [x], 2)
    np.testing.assert_array_equal(actual, [expected])
