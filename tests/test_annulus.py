"""Exercise the annulus parameter problem, quadrature and scalar device queries."""

import numpy as np
import pytest
import warp as wp

from warp_sc.annulus import AnnulusMap, _qinit
from warp_sc.core import Polygon, as_complex, to_numpy
from warp_sc.transforms import Composite

from .golden import cases


@pytest.mark.parametrize("device", wp.get_devices())
def test_annulus_goldens(device):
    """Compare the full square-annulus solve and both map directions with MATLAB."""
    for x, y, tol, desc in cases("annulus_private"):
        if "qwork_size" in y:
            beta = np.concatenate([x["ALFA0"], x["ALFA1"]]) - 1
            q, _ = _qinit(beta, int(x["nptq"][0]), device)
            np.testing.assert_equal(q.size, y["qwork_size"].prod(), err_msg=desc)
        else:
            m = AnnulusMap(Polygon(x["wOuter"], x["aOuter"], device), Polygon(x["wInner"], x["aInner"], device))
            if "wp" in y:
                np.testing.assert_allclose(m.eval(x["zp"]), y["wp"], atol=tol, rtol=0, err_msg=desc)
            else:
                np.testing.assert_allclose(m.evalinv(x["wp"]), y["zp"], atol=tol, rtol=0, err_msg=desc)


@pytest.mark.parametrize("device", wp.get_devices())
def test_thin_annulus(device):
    """Check the large-modulus theta transformation, boundary behavior and derivative."""
    outer = np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])
    inner = 0.75 * outer
    m = AnnulusMap(Polygon(outer, device=device), Polygon(inner, device=device))
    np.testing.assert_equal(m.u > 0.63, True)
    np.testing.assert_array_equal(m.eval(m.w0), outer)
    np.testing.assert_array_equal(m.eval(m.w1), inner)
    np.testing.assert_array_equal(np.isnan(m.eval([0j, 1.1j])), True)
    with pytest.raises(ValueError, match="vertex"):
        m.evalinv(inner[0])
    z = (1 + m.u) / 2 * np.exp(1j * np.array([0.22, 1.21, 2.79, 4.93]))
    np.testing.assert_allclose(m.evalinv(m.eval(z)), z, atol=2e-8, rtol=0)
    h = 1e-6
    difference = (m.eval(z + h) - m.eval(z - h)) / (2 * h)
    np.testing.assert_allclose(m.evaldiff(z), difference, atol=1e-6, rtol=0)


def test_triangular_hole():
    """Check inner and outer indexing with unequal boundary vertex counts."""
    outer = np.array([-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j])
    inner = 0.5 * np.exp(1j * np.pi * (2 * np.arange(1, 4) / 3 + 0.75))
    m = AnnulusMap(Polygon(outer, device="cpu"), Polygon(inner, device="cpu"))
    z = (1 + m.u) / 2 * np.exp(1j * np.arange(10))
    np.testing.assert_allclose(m.evalinv(m.eval(z)), z, atol=2e-8, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_annulus_composition(device):
    """Chain forward and inverse queries on device and replay them for new points on CUDA."""
    outer = np.array([0, 2, 2 + 2j, 2j])
    inner = (outer + 1 + 1j) / 2
    m = AnnulusMap(Polygon(outer, device=device), Polygon(inner, device=device))
    chain = Composite(m, Composite.inverse_member(m))
    z = np.array([0.71j, -0.82, 0.6 + 0.3j])
    inputs = as_complex(z, device)
    np.testing.assert_allclose(to_numpy(chain.eval_device(inputs)), z, atol=1e-8, rtol=0)
    if device.is_cuda:
        with wp.ScopedDevice(device):
            with wp.ScopedCapture() as capture:
                result = chain.eval_device(inputs)
            for points in (z, -z):
                wp.copy(inputs, as_complex(points, device))
                wp.capture_launch(capture.graph)
                np.testing.assert_allclose(to_numpy(result), points, atol=1e-8, rtol=0)
    # Device evaluators must signal singular inverse queries without
    # raising or reading intermediate arrays on the host.
    invalid = Composite(m).inverse().eval_device(as_complex(inner, device))
    np.testing.assert_array_equal(np.isnan(to_numpy(invalid)), True)
