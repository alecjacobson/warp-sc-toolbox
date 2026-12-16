"""Reference tests for strip and rectangle SC maps."""

import numpy as np
import pytest
import warp as wp

from warp_sc.core import Polygon, as_complex, to_numpy
from warp_sc.strip import RectMap, StripData, StripMap, stquad

from .golden import cases


@wp.kernel(enable_backward=False)
def _strip_integral_kernel(s: StripData, interval: wp.array[wp.vec2d], index: int, out: wp.array[wp.vec2d]):
    out[0] = stquad(s, interval[0], interval[1], index, False)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("name", ["stripmap", "rectmap"])
@pytest.mark.parametrize("suffix", ["class", "private"])
def test_strip_and_rectangle(device, name, suffix):
    """Compare solves, maps, inverse maps, derivatives, quadrature and error estimates."""
    filename = name + "_" + suffix
    group = "cases_stparam" if name == "stripmap" else "cases_rparam"
    solved = {}
    for x, y, tol, desc in cases(name + "_private", group):
        polygon = Polygon(x["w"], x["beta"] + 1, device=device)
        if name == "stripmap":
            m = StripMap(polygon, x["ends"], 1e-12)
        else:
            m = RectMap(polygon, x["corners"], 1e-12 if suffix == "private" else 1e-9)
        solved[desc.split(" / ", 1)[1]] = m
        if suffix == "private":
            for key, actual in [("z", m.prevertex), ("qdat", m.qdata), ("c", m.constant)]:
                np.testing.assert_allclose(actual, y[key], atol=tol, rtol=0, err_msg=desc)
            if "L" in y:
                np.testing.assert_allclose(m.strip_length, y["L"], atol=tol, rtol=0, err_msg=desc)
    for x, y, tol, desc in cases(filename):
        if desc.startswith(("ellip", "rparam", "stparam")):
            continue
        m = solved[desc.split(" / ", 1)[1]]
        key = next(iter(y))
        if key == "I":
            output = wp.empty(1, dtype=wp.vec2d, device=device)
            interval = as_complex([x["z1"][0], x["z2"][0]], device)
            wp.launch(
                _strip_integral_kernel, 1, inputs=[m.data, interval, int(x["sing1"][0]) - 1, output], device=device
            )
            actual = to_numpy(output)
        elif key == "acc":
            actual = m.accuracy()
        elif key == "wp":
            actual = m.eval(x["zp"])
        elif key == "fp":
            actual = m.evaldiff(x["zp"])
        elif key == "zp":
            actual, ok = m.evalinv(x["wp"], return_status=True)
            np.testing.assert_array_equal(ok, True, err_msg=desc)
        else:
            pytest.fail(f"Unhandled golden case {desc}")
        np.testing.assert_allclose(actual, y[key], atol=tol, rtol=0, err_msg=desc)


@pytest.mark.parametrize("device", wp.get_devices())
def test_rectangle_shape(device):
    """Verify the raw extension and continuation solves used in the vertex derivatives."""
    for x, y, tol, desc in cases("rectmap_vertexderiv"):
        polygon = Polygon(x["w"], x["beta"] + 1, device=device)
        m = RectMap(polygon, x["corners"], x["tol"][0])
        if "wp" in y:
            np.testing.assert_allclose(m.eval_raw(x["zp"]), y["wp"], atol=tol, rtol=0, err_msg=desc)
            np.testing.assert_equal(np.isnan(m.eval(x["zp"])[-1]), True)
        else:
            real, imag = m.vertex_deriv(x["zp"], x["h"][0])
            np.testing.assert_allclose(real, y["dfdwre"], atol=tol, rtol=0, err_msg=desc)
            np.testing.assert_allclose(imag, y["dfdwim"], atol=tol, rtol=0, err_msg=desc)


@pytest.mark.parametrize("device", wp.get_devices())
def test_unbounded_strip(device):
    """Recover the identity mapping when both ends map to parallel rays."""
    polygon = Polygon([-np.inf, 0, 1, np.inf, 1 + 1j, 1j], [0, 1, 1, 0, 1, 1], device=device)
    m = StripMap(polygon, (1, 4), 1e-10)
    p = np.array([3.7 + 0.2j, -2.2 + 0.4j, 0.25 + 0.9j])
    np.testing.assert_allclose(m.eval(p), p, rtol=0, atol=1e-12)
    np.testing.assert_allclose(m.evalinv(p), p, rtol=0, atol=1e-12)
    np.testing.assert_allclose(m.eval(m.prevertex), polygon.vertex, rtol=0, atol=1e-12)


@pytest.mark.parametrize("device", wp.get_devices())
def test_unbounded_target(device):
    """Cross an infinite vertex when mapping to a semi-infinite channel."""
    polygon = Polygon([0, 1, 2, np.inf, 3 + 1j, 2 + 1j, 1j], [0.5, 1, 1, 0, 1, 1, 0.5], device=device)
    rect = RectMap(polygon, (1, 3, 5, 7), 1e-10)
    np.testing.assert_array_equal(rect.corners(), [0, 2, 4, 6])
    for m in [rect, StripMap(polygon, (1, 6), 1e-10)]:
        p = np.array([0.3 + 0.35j, -0.1 + 0.8j, 0.2 + 0.1j])
        np.testing.assert_allclose(m.eval(m.prevertex), polygon.vertex, rtol=0, atol=1e-10)
        np.testing.assert_allclose(m.evalinv(m.eval(p)), p, rtol=0, atol=1e-9)
        np.testing.assert_array_less(m.accuracy(), 1e-8)
    with pytest.raises(ValueError, match="bounded"):
        rect.vertex_deriv([0.2 + 0.4j])


@pytest.mark.parametrize("device", wp.get_devices())
def test_top_edge_order(device):
    """Keep intermediate top-edge prevertices in decreasing real order through positive strip infinity."""
    polygon = Polygon(np.exp(2j * np.pi * np.arange(12) / 12), device=device)
    m = RectMap(polygon, (1, 4, 7, 10))
    top = m.prevertex[3:7]
    np.testing.assert_array_less(np.diff(top.real), 0)
    np.testing.assert_allclose(top.imag, top[0].imag, atol=1e-12, rtol=0)
    np.testing.assert_array_less(m.accuracy(), 1e-7)
