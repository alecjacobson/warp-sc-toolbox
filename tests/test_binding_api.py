"""Exercise named arguments and accessors from the NumPy bindings."""

import numpy as np
import pytest
import warp as wp

import warp_sc as sc

from .golden import cases

pytestmark = pytest.mark.parametrize("device", wp.get_devices())


def test_polygon_keywords(device):
    """Accept the original plural keywords and retain singular names for existing callers."""
    vertices = [0, 1, 1 + 1j, 1j]
    angles = [0.5] * 4
    polygon = sc.Polygon(vertices=vertices, angles=angles, device=device)
    np.testing.assert_equal(polygon.length, len(polygon))
    for other in [
        sc.Polygon(vertices=vertices, device=device),
        sc.Polygon(vertex=vertices, angle=angles, device=device),
    ]:
        np.testing.assert_array_equal(other.vertex, polygon.vertex)
        np.testing.assert_array_equal(other.angle, polygon.angle)
    with pytest.raises(TypeError, match="vertices"):
        sc.Polygon(vertices, vertex=vertices, device=device)
    with pytest.raises(TypeError, match="angles"):
        sc.Polygon(vertices, angles, angle=angles, device=device)


def test_inverse_keywords(device):
    """Accept wp as the inverse input keyword and preserve the points alias and status mask."""
    square = sc.Polygon([0, 1, 1 + 1j, 1j], device=device)
    for mapping in (
        sc.DiskMap(square),
        sc.HplMap(square),
        sc.ExterMap(square),
        sc.StripMap(polygon=square, ends=(1, 3)),
        sc.RectMap(polygon=square, corners=(1, 2, 3, 4)),
    ):
        z = np.array([0.3 + 0.4j])
        values = mapping.eval(zp=z)
        back, ok = mapping.evalinv(wp=values, return_status=True)
        np.testing.assert_array_equal(ok, True)
        np.testing.assert_allclose(back, z, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(mapping.evalinv(points=values), back)
        with pytest.raises(TypeError, match="wp"):
            mapping.evalinv(values, points=values)


def test_continuation_keywords(device):
    """Reuse corners and tolerance in positional, keyword and mixed continuation calls."""
    square = sc.Polygon([0, 1, 1 + 1j, 1j], device=device)
    old = sc.RectMap(polygon=square, corners=(1, 2, 3, 4), tol=1e-10)
    moved = sc.Polygon([0, 1.001, 1 + 1j, 1j], device=device)
    reference = sc.RectMap(old, moved)
    for mapping in [sc.RectMap(oldmap=old, polygon=moved), sc.RectMap(old, polygon=moved)]:
        np.testing.assert_equal(mapping.corners(), old.corners())
        np.testing.assert_equal(mapping.tol, old.tol)
        np.testing.assert_allclose(mapping.prevertex, reference.prevertex, atol=1e-12, rtol=0)
    with pytest.raises(TypeError, match="corners"):
        sc.RectMap(oldmap=old, polygon=moved, corners=(1, 2, 3, 4))


def test_cross_ratio_accessors(device):
    """Match the affine coefficients, center transform and zero-based quadrilateral graph."""
    for x, _, tol, desc in cases("crdiskmap_class", "cases_eval"):
        mapping = sc.CrDiskMap(sc.Polygon(x["w"], device=device), tol=1e-12)
        np.testing.assert_allclose(mapping.affine, x["aff"].reshape(-1, 2), rtol=0, atol=tol, err_msg=desc)
        np.testing.assert_allclose(mapping.wcfix, x["wcfix"], rtol=0, atol=tol, err_msg=desc)
        graph = mapping.qlgraph
        n = len(mapping.polygon)
        np.testing.assert_array_equal(graph.qlvert, x["Qqlvert"].reshape(4, -1) - 1)
        np.testing.assert_array_equal(graph.qledge, x["Qqledge"].reshape(4, -1) - 1)
        np.testing.assert_array_equal(graph.adjacent, x["Qadjacent"].reshape(n - 3, n - 3))
        np.testing.assert_array_equal(graph.edge[:, : n - 3], graph.qlvert[[0, 2]])
        np.testing.assert_array_equal(graph.edge[:, n - 3 :], [np.arange(n), (np.arange(n) + 1) % n])
