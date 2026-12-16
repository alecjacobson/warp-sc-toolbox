"""Golden and multi-chart regression tests for cross-ratio disk maps."""

import numpy as np
import pytest
import warp as wp

from tests.golden import cases
from warp_sc.core import Polygon, as_complex, to_numpy
from warp_sc.crdisk import CrDiskData, CrDiskMap, crderiv, crinvmap, crmap, crquad

pytestmark = pytest.mark.parametrize("device", wp.get_devices())


@wp.kernel(enable_backward=False)
def _integrate_kernel(
    z: wp.array[wp.vec2d],
    beta: wp.array[wp.float64],
    qdat: wp.array2d[wp.float64],
    start: wp.array[wp.vec2d],
    index: int,
    out: wp.array[wp.vec2d],
):
    out[0] = crquad(z, beta, qdat, start[0], index)


def test_radial_quadrature(device):
    """Integrate from a singular prevertex with the reference quadrature tables."""
    for inputs, expected, tol, desc in cases("crdiskmap_private", "cases_crquad"):
        out = wp.empty(1, dtype=wp.vec2d, device=device)
        wp.launch(
            _integrate_kernel,
            1,
            [
                as_complex(inputs["z"], device),
                wp.array(inputs["beta"], dtype=wp.float64, device=device),
                wp.array(inputs["qdat"], dtype=wp.float64, device=device),
                as_complex(inputs["z1"], device),
                int(inputs["sing1"][0]) - 1,
                out,
            ],
            device=device,
        )
        np.testing.assert_allclose(to_numpy(out), expected["I"], rtol=0, atol=tol, err_msg=desc)


def test_cross_ratio_parameters(device):
    """Solve the parameter problem and compare cross ratios and Gauss–Jacobi rules."""
    for inputs, expected, tol, desc in cases("crdiskmap_private", "cases_crparam"):
        polygon = Polygon(inputs["w"], inputs["beta"] + 1, device=device)
        mapping = CrDiskMap(polygon, 1e-12)
        np.testing.assert_allclose(mapping.crossratio, expected["cr"], rtol=0, atol=tol, err_msg=desc)
        np.testing.assert_allclose(mapping.qdata, expected["qdat"], rtol=0, atol=tol, err_msg=desc)


def test_crdiskmap_goldens(device):
    """Compare solved maps to every class and private evaluation, derivative and inverse case."""
    # Derivative fixtures contain no polygon. Use the matching eval case in
    # each group, just like the upstream CrDiskMap class tests.
    for name, groups in [
        ("crdiskmap_class", ("cases_eval", "cases_evalinv", "cases_evaldiff", "cases_accuracy")),
        ("crdiskmap_private", ("cases_crmap", "cases_crinvmap", "cases_crderiv")),
    ]:
        for group in groups:
            for reference, case in zip(cases(name, groups[0]), cases(name, group), strict=True):
                inputs, expected, tol, desc = case
                source = reference[0]
                polygon = Polygon(source["w"], source["beta"] + 1, device=device)
                mapping = CrDiskMap(polygon, 1e-12)
                np.testing.assert_array_equal(mapping.data.quads.numpy(), source["Qqlvert"].reshape(4, -1).T - 1)
                np.testing.assert_allclose(
                    to_numpy(mapping.data.aff), source["aff"].reshape(-1, 2), rtol=0, atol=tol, err_msg=desc
                )
                if "wp" in expected:
                    actual = mapping.eval(inputs["zp"])
                    target = expected["wp"]
                elif "zp" in expected:
                    actual = mapping.evalinv(inputs["wp"])
                    target = expected["zp"]
                elif "fp" in expected:
                    actual = mapping.evaldiff(inputs["zp"])
                    target = expected["fp"]
                else:
                    actual = mapping.accuracy()
                    target = expected["acc"]
                np.testing.assert_allclose(actual, target, rtol=0, atol=tol, err_msg=desc)


@wp.kernel(enable_backward=False)
def _roundtrip_kernel(
    data: CrDiskData,
    points: wp.array[wp.vec2d],
    back: wp.array[wp.vec2d],
    derivative: wp.array[wp.vec2d],
):
    i = wp.tid()
    z = points[i]
    back[i] = crinvmap(data, crmap(data, z))
    derivative[i] = crderiv(data, z)


@pytest.mark.parametrize(
    "vertices",
    [
        np.exp(2j * np.pi * np.arange(8) / 8),
        [1j, -1 + 1j, -1 - 1j, 1 - 1j, 1, 0],
    ],
    ids=["octagon", "L"],
)
def test_multiple_chart_roundtrip(device, vertices):
    """Exercise wrapped triangulation and inter-chart transformations in a caller kernel."""
    mapping = CrDiskMap(Polygon(vertices, device=device), 1e-10)
    points = 0.5 * np.exp(2j * np.pi * np.arange(24) / 24)
    z = as_complex(points, device)
    back = wp.empty_like(z)
    derivative = wp.empty_like(z)
    wp.launch(_roundtrip_kernel, len(points), [mapping.data, z, back, derivative], device=device)
    np.testing.assert_allclose(to_numpy(back), points, rtol=0, atol=1e-6)
    np.testing.assert_array_less(mapping.accuracy(), 1e-6)
    h = 1e-5
    numerical = (mapping.eval(points + h) - mapping.eval(points - h)) / (2 * h)
    np.testing.assert_allclose(to_numpy(derivative), numerical, rtol=0, atol=1e-4)
    np.testing.assert_array_equal(np.isnan(mapping.eval([2 + 1j])), [True])
    np.testing.assert_array_equal(np.isnan(mapping.evalinv([10 + 1j])), [True])


def test_narrow_channel(device):
    """Reject the unsupported narrow-channel split before starting the solve."""
    vertices = [4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j]
    with pytest.raises(NotImplementedError, match="narrow-channel"):
        CrDiskMap(Polygon(vertices, device=device))
