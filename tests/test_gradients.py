"""Check point derivatives in caller kernels under Warp reverse mode."""

import numpy as np
import pytest
import warp as wp

import warp_sc.gradients  # noqa: F401
from warp_sc.annulus import AnnulusData, AnnulusMap, annulus_inverse_map, annulus_map
from warp_sc.canonical import DiskMap, ExterMap, HplMap, MapData, derivative, forward_map, inverse_from, inverse_map
from warp_sc.core import C, Polygon, as_complex, to_numpy
from warp_sc.crdisk import CrDiskData, CrDiskMap, crinvmap, crmap
from warp_sc.strip import RectMap, StripData, StripMap, rect_inverse, rect_map, strip_inverse, strip_map


@wp.kernel
def _canonical_kernel(m: MapData, points: wp.array[C], mode: int, out: wp.array[C]):
    i = wp.tid()
    x = points[i]
    if mode == 0:
        out[i] = forward_map(m, x)
    elif mode == 1:
        z, _ok = inverse_map(m, x)
        out[i] = z
    elif mode == 2:
        out[i] = derivative(m, x)
    else:
        guess, _status = inverse_from(m, x, C())
        out[i] = guess


@wp.kernel
def _strip_kernel(m: StripData, points: wp.array[C], mode: int, out: wp.array[C]):
    i = wp.tid()
    x = points[i]
    if m.rectangle:
        if mode == 0:
            out[i] = rect_map(m, x)
        else:
            z, _ok = rect_inverse(m, x)
            out[i] = z
    else:
        if mode == 0:
            out[i] = strip_map(m, x)
        else:
            y, _success = strip_inverse(m, x)
            out[i] = y


@wp.kernel
def _cross_ratio_kernel(m: CrDiskData, points: wp.array[C], mode: int, out: wp.array[C]):
    i = wp.tid()
    if mode == 0:
        out[i] = crmap(m, points[i])
    else:
        out[i] = crinvmap(m, points[i])


@wp.kernel
def _annulus_kernel(m: AnnulusData, points: wp.array[C], mode: int, out: wp.array[C]):
    i = wp.tid()
    if mode == 0:
        out[i] = annulus_map(m, points[i])
    else:
        out[i] = annulus_inverse_map(m, points[i])


def _check_query(m, values, query_kernel, mode, device):
    operation = (m.eval, m.evalinv, m.evaldiff, m.evalinv)[mode]
    points = as_complex(values, device)
    points.requires_grad = True
    result = wp.empty_like(points, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(query_kernel, points.size, inputs=[m.data, points, mode], outputs=[result], device=device)
    np.testing.assert_allclose(to_numpy(result), operation(values), atol=1e-7, rtol=0)
    weights = np.array([0.37 + 0.51j, -1.1 + 0.7j])
    tape.backward(grads={result: as_complex(weights, device)})
    h = 1e-5
    columns = []
    for direction in (1, 1j):
        partial = (operation(values + h * direction) - operation(values - h * direction)) / (2 * h)
        columns.append((partial * np.conj(weights)).real)
    np.testing.assert_allclose(to_numpy(points.grad), columns[0] + 1j * columns[1], atol=2e-6, rtol=5e-6)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("domain", ["disk", "halfplane", "exterior", "strip", "rectangle", "cross-ratio", "annulus"])
def test_point_gradients(device, domain):
    """Compare adjoints of both map directions against independent real and imaginary perturbations."""
    square = np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])
    polygon = Polygon(square, device=device)
    points = np.array([0.29 + 0.4j, -0.16 + 0.52j])
    if domain in ("disk", "halfplane", "exterior"):
        mapping = {"disk": DiskMap, "halfplane": HplMap, "exterior": ExterMap}[domain](polygon, 1e-10)
        query_kernel = _canonical_kernel
    elif domain == "strip":
        mapping = StripMap(polygon, (1, 3), 1e-10)
        query_kernel = _strip_kernel
    elif domain == "rectangle":
        mapping = RectMap(polygon, (1, 2, 3, 4), 1e-10)
        query_kernel = _strip_kernel
    elif domain == "cross-ratio":
        mapping = CrDiskMap(polygon, 1e-10)
        query_kernel = _cross_ratio_kernel
    else:
        mapping = AnnulusMap(polygon, Polygon(0.5 * square, device=device))
        points = (1 + mapping.u) / 2 * np.exp(1j * np.array([0.31, 1.88]))
        query_kernel = _annulus_kernel
    _check_query(mapping, points, query_kernel, 0, device)
    images = mapping.eval(points)
    _check_query(mapping, images, query_kernel, 1, device)
    if domain == "disk":
        _check_query(mapping, points, query_kernel, 2, device)
        _check_query(mapping, images, query_kernel, 3, device)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("mode", [0, 1, 3])
def test_masked_queries(device, mode):
    """Keep masked failures out of the gradient and flag active invalid results."""
    m = DiskMap(Polygon([0, 1, 1 + 1j, 1j], device=device))
    points = as_complex([5 + 2j, 5 + 2j], device)
    points.requires_grad = True
    result = wp.empty_like(points, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_canonical_kernel, 2, inputs=[m.data, points, mode], outputs=[result], device=device)
    tape.backward(grads={result: as_complex([0j, 1j], device)})
    grad = to_numpy(points.grad)
    np.testing.assert_equal(grad[0], 0j)
    np.testing.assert_equal(np.isnan(grad[1]), True)
