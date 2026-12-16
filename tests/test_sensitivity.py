"""Compare implicit disk shape derivatives with independent nonlinear solves."""

import numpy as np
import pytest
import warp as wp

from warp_sc.canonical import DiskMap, HplMap
from warp_sc.core import C, Polygon, as_complex, to_numpy
from warp_sc.sensitivity import DiskSensitivity, DiskVariationData, disk_inverse_shape_jvp, disk_shape_jvp


@wp.kernel(enable_backward=False)
def _transport_kernel(
    shape: DiskVariationData,
    z: wp.array[C],
    w: wp.array[C],
    forward: wp.array[C],
    inverse: wp.array[C],
    valid: wp.array[bool],
):
    i = wp.tid()
    forward[i] = disk_shape_jvp(shape, z[i])
    value, ok = disk_inverse_shape_jvp(shape, w[i])
    inverse[i] = value
    valid[i] = ok


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize(
    "vertices",
    [
        [0, 1, 1j],
        [4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j],
        [1j, -1 + 1j, -1 - 1j, 1 - 1j, 1, 0],
    ],
    ids=["triangle", "irregular", "concave"],
)
def test_implicit_shape(device, vertices):
    """Differentiate roots and both query directions while keeping the base map unchanged."""
    m = DiskMap(Polygon(vertices, device=device), 1e-12)
    base_vertices = m.polygon.vertex
    prevertex = m.prevertex.copy()
    original = m._parameters.numpy().copy()
    factor = DiskSensitivity(m)
    z = np.array([0.1 + 0.25j, -0.21 + 0.4j, 0j, 0.5 - 0.3j])
    w = m.eval(z)
    # The comparison step differs from the internal residual sampling step.
    h = 3e-5
    for direction in [np.exp(2.1j * np.arange(len(vertices))), np.arange(len(vertices)) == 1]:
        variation = factor.direction(direction)
        plus = DiskMap(Polygon(base_vertices + h * direction, device=device), 1e-12)
        minus = DiskMap(Polygon(base_vertices - h * direction, device=device), 1e-12)
        dy = (plus._parameters.numpy() - minus._parameters.numpy()) / (2 * h)
        df = (plus.eval(z) - minus.eval(z)) / (2 * h)
        dz = (plus.evalinv(w) - minus.evalinv(w)) / (2 * h)
        np.testing.assert_allclose(variation.data.dy.numpy(), dy, rtol=1e-6, atol=5e-7)
        np.testing.assert_allclose(variation.eval(z), df, rtol=1e-6, atol=5e-7)
        np.testing.assert_allclose(variation.evalinv(w), dz, rtol=1e-6, atol=5e-7)
    np.testing.assert_array_equal(m.prevertex, prevertex)
    np.testing.assert_array_equal(m._parameters.numpy(), original)
    np.testing.assert_array_equal(m.eval(z), w)


@pytest.mark.parametrize("device", wp.get_devices())
def test_translation_in_kernel(device):
    """Verify the exact translation identity and the invalid-query status in a user kernel."""
    m = DiskMap(Polygon([0, 1, 1 + 1j, 1j], device=device), 1e-12)
    factor = DiskSensitivity(m)
    velocity = 0.6 - 0.8j
    variation = factor.direction(as_complex([velocity] * 4, device))
    # A second direction must not overwrite any of the first one's data.
    zero = factor.direction(np.zeros(4))
    points = np.array([0.1 + 0.2j, -0.22 + 0.4j])
    np.testing.assert_array_equal(zero.eval(points), 0j)
    z = as_complex(np.append(points, 2j), device)
    w = as_complex(np.append(m.eval(points), 10j), device)
    f = wp.empty_like(z)
    g = wp.empty_like(z)
    valid = wp.empty(z.size, dtype=bool, device=device)
    wp.launch(_transport_kernel, z.size, inputs=[variation.data, z, w, f, g, valid], device=device)
    np.testing.assert_allclose(to_numpy(f)[:-1], velocity, atol=1e-8, rtol=0)
    np.testing.assert_allclose(to_numpy(g)[:-1], -velocity / m.evaldiff(points), atol=1e-8, rtol=0)
    np.testing.assert_equal(np.isnan(to_numpy(f)[-1]), True)
    np.testing.assert_equal(np.isnan(to_numpy(g)[-1]), True)
    np.testing.assert_array_equal(valid.numpy(), [True, True, False])


@pytest.mark.parametrize("device", wp.get_devices())
def test_sensitivity_errors(device):
    """Reject unsupported parameterizations, singular geometry and malformed directions."""
    p = Polygon([0, 1, 1 + 1j, 1j], device=device)
    with pytest.raises(TypeError, match="direct DiskMap"):
        DiskSensitivity(HplMap(p))
    with pytest.raises(ValueError, match="flat"):
        DiskSensitivity(DiskMap(Polygon([0, 0.5, 1, 1 + 1j, 1j], device=device)))
    m = DiskMap(p)
    with pytest.raises(ValueError, match="step"):
        DiskSensitivity(m, step=0)
    factor = DiskSensitivity(m)
    with pytest.raises(ValueError, match="direction"):
        factor.direction([1])
    with pytest.raises(ValueError, match="nonfinite"):
        factor.direction([1, 0, np.nan, 0])


@pytest.mark.parametrize("gpu", wp.get_cuda_devices())
def test_capture_direction_and_queries(gpu):
    """Replay an update and both JVPs with changing directions, including failed updates."""
    m = DiskMap(Polygon([0, 1, 1 + 1j, 1j], device=gpu), 1e-12)
    factor = DiskSensitivity(m)
    dw = as_complex(np.zeros(4), gpu)
    variation = factor.direction(dw)
    points = np.array([0.1 + 0.2j, -0.22 + 0.4j])
    images = m.eval(points)
    z = as_complex(points, gpu)
    w = as_complex(images, gpu)
    f = wp.empty_like(z)
    g = wp.empty_like(z)
    valid = wp.empty(z.size, dtype=bool, device=gpu)
    args = [variation.data, z, w, f, g, valid]
    wp.launch(_transport_kernel, z.size, inputs=args, device=gpu)
    with wp.ScopedCapture(device=gpu) as capture:
        variation.update(dw)
        wp.launch(_transport_kernel, z.size, inputs=args, device=gpu)
    for direction in ([1, 0, 0, 0], [0, np.nan, 0, 0], [1j, -1, 0, 0]):
        wp.copy(dw, as_complex(direction, gpu))
        wp.capture_launch(capture.graph)
        if np.isnan(direction).any():
            np.testing.assert_equal(variation.data.status.numpy()[0], 3)
            np.testing.assert_array_equal(valid.numpy(), False)
            np.testing.assert_array_equal(np.isnan(to_numpy(f)), True)
            np.testing.assert_array_equal(np.isnan(to_numpy(g)), True)
        else:
            reference = factor.direction(direction)
            np.testing.assert_equal(variation.data.status.numpy()[0], 0)
            np.testing.assert_array_equal(valid.numpy(), True)
            np.testing.assert_allclose(to_numpy(f), reference.eval(points), rtol=0, atol=1e-12)
            np.testing.assert_allclose(to_numpy(g), reference.evalinv(images), rtol=0, atol=1e-12)
