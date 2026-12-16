"""Check map construction separately from queries with fixed reference parameters."""

import numpy as np
import pytest
import warp as wp

from warp_sc import Polygon, DiskMap, HplMap, ExterMap, as_complex, to_numpy
from warp_sc.canonical import MapData, dabsquad, quadrature, _query
from .golden import cases

families = [("disk", DiskMap), ("hpl", HplMap), ("exter", ExterMap)]


@wp.kernel(enable_backward=False)
def _integrate(
    m: MapData, a: wp.array[wp.vec2d], b: wp.array[wp.vec2d], s: wp.array[int], arc: bool, out: wp.array[wp.vec2d]
):
    i = wp.tid()
    if arc:
        out[i] = wp.vec2d(dabsquad(m, a[i], b[i], s[i] - 1), wp.float64(0.0))
    else:
        out[i] = quadrature(m, a[i], b[i], s[i] - 1)


def _fixed(x, kind, device, exterior_class):
    state = MapData()
    state.kind = kind
    state.z = as_complex(x["z"], device)
    b = x["beta"]
    if exterior_class:
        b = -b[::-1]
    state.beta = wp.array(b, dtype=wp.float64, device=device)
    if "w" in x:
        state.w = as_complex(x["w"][::-1] if exterior_class else x["w"], device)
    if "c" in x:
        state.c = as_complex(x["c"], device)
    q = x.get("qdat", np.zeros((1, 2 * (len(b) + 1 - int(kind == 1)))))
    state.q = wp.array(q, dtype=wp.float64, device=device)
    state.tol = 10.0 ** -q.shape[0]
    return state


def _compare(x, y, tol, desc, family, device, is_class):
    if "qdat" in y:
        w, b = x["w"], x["beta"]
        if family is ExterMap:
            w, b = w[::-1], -b[::-1]
        solved = family(Polygon(w, 1 + b, device), 10.0 ** -len(y["qdat"]))
        for value, key in [(solved.prevertex, "z"), (solved.constant, "c"), (solved.qdata, "qdat")]:
            np.testing.assert_allclose(value, y[key], atol=tol, rtol=0, err_msg=desc)
        return
    state = _fixed(x, family.kind, device, is_class and family is ExterMap)
    key = next(iter(y))
    out = wp.empty(len(y[key]), dtype=wp.vec2d, device=device)
    if key == "I":
        args = [
            state,
            as_complex(x["z1"], device),
            as_complex(x["z2"], device),
            wp.array(x["sing1"], dtype=int, device=device),
            "absquad" in desc,
            out,
        ]
        wp.launch(_integrate, out.size, inputs=args, device=device)
    elif key == "acc":
        m = family.__new__(family)
        m.data = state
        m._error = None
        np.testing.assert_allclose(m.accuracy(), y[key], atol=tol, rtol=0, err_msg=desc)
        return
    else:
        mode = {"wp": 0 if is_class else 3, "zp": 1, "fp": 2}[key]
        points = as_complex(x["wp" if mode == 1 else "zp"], device)
        ok = wp.empty(out.size, dtype=bool, device=device)
        wp.launch(_query, out.size, inputs=[state, points, mode, out, ok], device=device)
        if mode == 1:
            np.testing.assert_array_equal(ok.numpy(), True, err_msg=desc)
    np.testing.assert_allclose(to_numpy(out), y[key], atol=tol, rtol=0, err_msg=desc)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("name,family", families)
@pytest.mark.parametrize("suffix", ["private", "class"])
def test_reference(name, family, device, suffix):
    """Reproduce reference solutions, quadratures, queries and error estimates."""
    for x, y, tol, desc in cases(name + "map_" + suffix):
        _compare(x, y, tol, desc, family, device, suffix == "class")


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("name,family", families)
def test_constructed(name, family, device):
    """Use freshly solved parameters for the class reference samples."""
    for x, y, tol, desc in cases(name + "map_class", "cases_eval"):
        m = family(Polygon(x["w"], 1 + x["beta"], device), 1.0e-12)
        np.testing.assert_allclose(m.eval(x["zp"]), y["wp"], atol=tol, rtol=0)
        np.testing.assert_allclose(m.evalinv(y["wp"]), x["zp"], atol=1.0e-9, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_disk_corners_and_failure(device):
    """Map vertices exactly, guard invalid points and preserve the input shape."""
    m = DiskMap(Polygon([0, 1, 1 + 1j, 1j], device=device))
    np.testing.assert_allclose(m.eval(m.prevertex), m.polygon.vertex, atol=0)
    np.testing.assert_allclose(m.evalinv(m.polygon.vertex), m.prevertex, atol=0)
    z, ok = m.evalinv([[0.5 + 0.5j, complex(np.nan, 0), 3 + 1j]], return_status=True)
    np.testing.assert_array_equal(ok, [[True, False, False]])
    np.testing.assert_array_equal(np.isnan(z), ~ok)
    np.testing.assert_equal(m.eval([]).size, 0)
    np.testing.assert_equal(np.isnan(m.eval([1.1])[0]), True)
