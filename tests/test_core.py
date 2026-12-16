import numpy as np
import pytest
import warp as wp

from warp_sc.core import Polygon, scangle, isinpoly, gaussj, scqdata
from .golden import cases


@pytest.mark.parametrize("device", wp.get_devices())
def test_geometry(device):
    """Match orientation, angle and point inclusion conventions."""
    for x, y, tol, desc in cases("polygon"):
        p = Polygon(x["w"], x["alpha"], device=device)
        np.testing.assert_allclose(p.angle, y["angle"], rtol=0, atol=tol)
        np.testing.assert_allclose(p.vertex, y["vertex"], rtol=0, atol=tol)
        np.testing.assert_equal(p.is_inf, bool(y["isinf"][0]))
    for x, y, tol, desc in cases("isinpoly"):
        np.testing.assert_equal(isinpoly(x["z"], x["w"], device=device), y["idx"])
    for x, y, tol, desc in cases("scangle_scfix", "cases_angle"):
        np.testing.assert_allclose(scangle(x["w"], device), y["beta"], atol=tol, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_quadrature(device):
    """Match every Gauss–Jacobi rule and SC table at its original tolerance."""
    for x, y, tol, desc in cases("gaussj"):
        z, w = gaussj(int(x["n"][0]), x["alf"][0], x["bet"][0], device)
        np.testing.assert_allclose(z, y["z"], rtol=0, atol=tol)
        np.testing.assert_allclose(w, y["w"], rtol=0, atol=tol)
    for x, y, tol, desc in cases("scqdata"):
        q = scqdata(x["beta"], int(x["nqpts"][0]), device)
        np.testing.assert_allclose(q.numpy(), y["qdat"], rtol=0, atol=tol)


@pytest.mark.parametrize("device", wp.get_devices())
def test_polygon_fix(device):
    """Match every map-specific vertex rotation and insertion."""
    from warp_sc.fix import scfix

    for x, y, tol, desc in cases("scangle_scfix", "cases_scfix"):
        result = scfix(x["type"], x["w"], x["beta"], x["aux"], device)
        for data, field in zip(result, ("w", "beta", "aux")):
            np.testing.assert_allclose(data, y[field], rtol=0, atol=tol, err_msg=desc)
