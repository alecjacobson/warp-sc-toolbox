"""Check implicit derivatives of the three direct canonical maps."""

import numpy as np
import pytest
import warp as wp

from warp_sc.canonical import DiskMap, ExterMap, HplMap
from warp_sc.core import C, D, Polygon, as_complex, to_numpy
from warp_sc.sensitivity import (
    MapSensitivity,
    MapVariationData,
    ParameterAdjointData,
    map_inverse_shape_jvp,
    map_shape_jvp,
    parameter_vjp,
)

_HEXAGON = np.array([4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j])


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("family", [HplMap, ExterMap])
def test_canonical_variation(device, family):
    """Match independent forward, inverse and parameter changes in public vertex order."""
    m = family(Polygon(_HEXAGON, device=device), 1e-12)
    factor = MapSensitivity(m)
    w = m.polygon.vertex.copy()
    z = np.array([0.21 + 0.3j, -0.34 + 0.51j, 1.6j if family is HplMap else 0.06 - 0.08j])
    image = m.eval(z)
    dw = np.exp(2.1j * np.arange(len(w)))
    variation = factor.direction(dw)
    step = 3e-5
    plus = family(Polygon(w + step * dw, device=device), 1e-12)
    minus = family(Polygon(w - step * dw, device=device), 1e-12)
    dy = (plus._parameters.numpy() - minus._parameters.numpy()) / (2 * step)
    df = (plus.eval(z) - minus.eval(z)) / (2 * step)
    dz = (plus.evalinv(image) - minus.evalinv(image)) / (2 * step)
    np.testing.assert_allclose(variation.data.dy.numpy(), dy, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(variation.eval(z), df, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(variation.evalinv(image), dz, rtol=1e-6, atol=1e-7)
    invalid = [-1j, 0, np.inf] if family is HplMap else [0, 1, 2j, np.inf]
    np.testing.assert_array_equal(np.isnan(variation.eval(invalid)), True)
    np.testing.assert_array_equal(np.isnan(variation.evalinv([np.inf, w[0]])), True)
    np.testing.assert_array_equal(m.eval(z), image)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("family", [DiskMap, HplMap, ExterMap])
def test_parameter_pullback(device, family):
    """Verify every real coordinate of a parameter loss against a fresh pair of solves."""
    m = family(Polygon(_HEXAGON, device=device), 1e-12)
    factor = MapSensitivity(m)
    w = m.polygon.vertex
    # This asymmetric example requires row permutations in the transposed solve.
    seed = np.linspace(-0.7, 0.91, factor.parameters.size)
    adjoint = factor.parameter_vjp(seed)
    snapshot = adjoint.numpy()
    expected = np.zeros_like(w)
    step = 3e-5
    for j in range(len(w)):
        for axis in (1, 1j):
            change = np.zeros_like(w)
            change[j] = step * axis
            plus = family(Polygon(w + change, device=device), 1e-12)
            minus = family(Polygon(w - change, device=device), 1e-12)
            dy = (plus._parameters.numpy() - minus._parameters.numpy()) / (2 * step)
            expected[j] += axis * np.dot(seed, dy)
    np.testing.assert_allclose(snapshot, expected, rtol=2e-6, atol=2e-7)
    dw = np.exp(1.23j * np.arange(len(w)))
    variation = factor.direction(dw)
    np.testing.assert_allclose(np.vdot(snapshot, dw).real, seed @ variation.data.dy.numpy(), atol=3e-8, rtol=1e-7)
    # A uniform translation leaves the normalized parameters unchanged.
    np.testing.assert_allclose(np.sum(snapshot), 0, atol=3e-8, rtol=0)
    other = factor.parameter_vjp(-seed)
    np.testing.assert_allclose(other.numpy(), -snapshot, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(adjoint.numpy(), snapshot)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("family", [DiskMap, HplMap])
def test_empty_parameter_pullback(device, family):
    """Return a zero vertex gradient for a triangle without free parameters."""
    factor = MapSensitivity(family(Polygon([0, 1, 1j], device=device)))
    np.testing.assert_array_equal(factor.parameter_vjp([]).numpy(), np.zeros(3))


@pytest.mark.parametrize("device", wp.get_devices())
def test_pullback_errors(device):
    """Reject incorrect parameter seeds and invalidate stale gradients after failed updates."""
    with pytest.raises(TypeError, match="direct"):
        MapSensitivity(Polygon(_HEXAGON, device=device))
    factor = MapSensitivity(HplMap(Polygon(_HEXAGON, device=device)))
    with pytest.raises(ValueError, match="cotangent"):
        factor.parameter_vjp([1])
    with pytest.raises(TypeError, match="real"):
        factor.parameter_vjp([1j, 2, 3])
    with pytest.raises(ValueError, match="finite"):
        factor.parameter_vjp([0, np.nan, 1])
    adjoint = factor.parameter_vjp([1, 2, 3])
    with pytest.raises(ValueError, match="float64"):
        adjoint.update(wp.ones(3, dtype=wp.float32, device=device))
    adjoint.update(wp.array([0, 1, np.inf], dtype=D, device=device))
    np.testing.assert_equal(adjoint.data.status.numpy()[0], 3)
    np.testing.assert_array_equal(np.isnan(adjoint.numpy()), True)
    adjoint.update(wp.zeros_like(factor.parameters))
    np.testing.assert_equal(adjoint.data.status.numpy()[0], 0)
    np.testing.assert_array_equal(adjoint.numpy(), 0)


@wp.kernel(enable_backward=False)
def _variation_kernel(v: MapVariationData, z: wp.array[C], w: wp.array[C], df: wp.array[C], dz: wp.array[C]):
    i = wp.tid()
    df[i] = map_shape_jvp(v, z[i])
    preimage_change, ok = map_inverse_shape_jvp(v, w[i])
    dz[i] = wp.where(ok, preimage_change, C(D(wp.nan)))


@wp.kernel(enable_backward=False)
def _user_adjoint_kernel(a: ParameterAdjointData, seed: wp.array[D], valid: wp.array[bool]):
    valid[0] = parameter_vjp(a, seed)


@pytest.mark.parametrize("device", wp.get_cuda_devices())
def test_capture_parameter_vjp(device):
    """Replay the user-kernel and update APIs with fresh cotangents and vertex directions."""
    m = ExterMap(Polygon(_HEXAGON, device=device), 1e-12)
    factor = MapSensitivity(m)
    seed = wp.ones_like(factor.parameters)
    dw = wp.zeros_like(m.data.w)
    v = factor.direction(dw)
    a = factor.parameter_vjp(seed)
    b = factor.parameter_vjp(seed)
    points = np.array([0.21 + 0.3j, 0.06 - 0.08j])
    images = m.eval(points)
    z = as_complex(points, device)
    w = as_complex(images, device)
    df = wp.empty_like(z)
    dz = wp.empty_like(z)
    valid = wp.empty(1, dtype=bool, device=device)

    def pipeline():
        v.update(dw)
        a.update(seed)
        wp.launch(_user_adjoint_kernel, 1, inputs=[b.data, seed, valid], device=device)
        wp.launch(_variation_kernel, z.size, inputs=[v.data, z, w, df, dz], device=device)

    pipeline()
    with wp.ScopedCapture(device=device) as capture:
        pipeline()
    for scale in (1.0, np.nan, -0.5):
        direction = scale * np.exp(1.23j * np.arange(dw.size))
        cotangent = scale * np.linspace(-0.7, 0.91, seed.size)
        wp.copy(dw, as_complex(direction, device))
        wp.copy(seed, wp.array(cotangent, dtype=D, device=device))
        wp.capture_launch(capture.graph)
        np.testing.assert_equal(valid.numpy()[0], np.isfinite(scale))
        np.testing.assert_array_equal(a.numpy(), b.numpy())
        if np.isfinite(scale):
            reference = factor.direction(direction)
            np.testing.assert_allclose(to_numpy(df), reference.eval(points), rtol=0, atol=1e-12)
            np.testing.assert_allclose(to_numpy(dz), reference.evalinv(images), rtol=0, atol=1e-12)
            np.testing.assert_allclose(a.numpy(), factor.parameter_vjp(cotangent).numpy(), rtol=0, atol=1e-12)
        else:
            np.testing.assert_array_equal(np.isnan(v.data.dy.numpy()), True)
            np.testing.assert_array_equal(np.isnan(to_numpy(df)), True)
            np.testing.assert_array_equal(np.isnan(to_numpy(dz)), True)
            np.testing.assert_array_equal(np.isnan(a.numpy()), True)
