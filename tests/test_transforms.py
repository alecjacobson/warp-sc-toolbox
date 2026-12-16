"""Reference comparisons for Möbius transformations and composites."""

import numpy as np
import pytest
import warp as wp

from tests.golden import cases
from warp_sc.canonical import DiskMap
from warp_sc.core import Polygon, as_complex, to_numpy
from warp_sc.transforms import Composite, Moebius

pytestmark = pytest.mark.parametrize("device", wp.get_devices())


def _check(actual, expected, tol, desc, derivative=False):
    # The toolbox treats the complex plane as having one point at
    # infinity. A derivative at infinity can also be undefined.
    valid = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), valid, err_msg=desc)
    if not derivative:
        np.testing.assert_array_equal(np.isinf(actual), np.isinf(expected), err_msg=desc)
    np.testing.assert_allclose(actual[valid], expected[valid], rtol=0, atol=tol, err_msg=desc)


def test_moebius_triples(device):
    """Map three points including infinity and retain the renumbered triples."""
    for group in ("cases_construct", "cases_invpoints"):
        for x, y, tol, desc in cases("moebius", group):
            transform = Moebius(x["z"], x["w"], device=device)
            _check(transform.eval(x["z"]), x["w"], tol, desc)
            suffix = ""
            if group == "cases_invpoints":
                transform = transform.inverse()
                suffix = "_inv"
            for key in ("coeff", "source", "image"):
                _check(getattr(transform, key), y[key + suffix], tol, desc)


def test_moebius_queries(device):
    """Check the forward map and derivative at finite points, poles and infinity."""
    for x, y, tol, desc in cases("moebius", "cases_eval"):
        transform = Moebius(x["coeff"], device=device)
        _check(transform.eval(x["zp"]), y["fp"], tol, desc)
        _check(transform.diff(x["zp"]), y["dp"], tol, desc, derivative=True)


def test_moebius_arithmetic(device):
    """Compare scalar operations, inversion and normalization coefficient by coefficient."""
    for x, y, tol, desc in cases("moebius", "cases_ops"):
        transform = Moebius(x["coeff"], device=device)
        scalar = x["s"][0]
        for name, result in (
            ("inv", transform.inverse()),
            ("normal", transform.normal()),
            ("neg", -transform),
            ("plus", transform + scalar),
            ("minus", transform - scalar),
            ("times", transform * scalar),
            ("rdiv", transform / scalar),
            ("ldiv", scalar / transform),
        ):
            _check(result.coeff, y["coeff_" + name], tol, desc)


def test_moebius_compose(device):
    """Check exact composition order in coefficients and evaluated values."""
    for x, y, tol, desc in cases("moebius", "cases_compose"):
        outer = Moebius(x["coeff1"], device=device)
        combined = outer.compose(Moebius(x["coeff2"], device=device))
        _check(combined.coeff, y["coeff"], tol, desc)
        _check(combined.eval(x["zp"]), y["fp"], tol, desc)


def test_composite(device):
    """Chain Möbius and disk maps in each recorded order on one device."""
    for x, y, tol, desc in cases("composite"):
        disk = DiskMap(Polygon(x["w"], x["beta"] + 1, device=device), tol=1e-12)
        pre = Moebius(x["coeff_pre"], device=device)
        post = Moebius(x["coeff_post"], device=device)
        if "nmaps" in y:
            transform = Composite(Composite(pre, disk)).append(post)
            np.testing.assert_equal(len(transform), int(y["nmaps"][0]))
        elif x["order"] == "map_then_mob":
            transform = Composite(disk, post)
        elif x["order"] == "mob_then_map":
            transform = Composite(pre, disk)
        else:
            np.testing.assert_equal(x["order"], "mob_map_mob")
            transform = Composite(pre, disk, post)
        if "zp" in y:
            transform = transform.inverse()
            points = x["wp"]
            target = y["zp"]
        else:
            points = x["zp"]
            target = y["wp"]
        _check(transform.eval(points), target, tol, desc)
        actual = transform.eval_device(as_complex(points, device))
        _check(to_numpy(actual), target, tol, desc)


def test_inline_member(device):
    """Reject inverse and device evaluation of a host-only callback."""
    transform = Composite(Composite.function(np.square, "square"))
    np.testing.assert_array_equal(transform.eval([2, 3]), [4, 9])
    with pytest.raises(ValueError, match="square"):
        transform.inverse()
    with pytest.raises(TypeError, match="square"):
        transform.eval_device(as_complex([2, 3], device))
