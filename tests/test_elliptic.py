"""Compare complete elliptic integrals and Jacobi functions with the MATLAB exports."""

import numpy as np
import pytest
import warp as wp

from warp_sc.core import as_complex, to_numpy
from warp_sc.elliptic import ellipjc, ellipkkp

from .golden import cases


@wp.kernel
def _elliptic_kernel(length: wp.array[wp.float64], u: wp.array[wp.vec2d], output: wp.array2d[wp.vec2d]):
    i = wp.tid()
    k, kp = ellipkkp(length[i])
    sn, cn, dn = ellipjc(u[i], length[i])
    output[i, 0] = wp.vec2d(k, kp)
    output[i, 1] = sn
    output[i, 2] = cn
    output[i, 3] = dn


@pytest.mark.parametrize("device", wp.get_devices())
def test_elliptic(device):
    """Check both quarter periods and all three complex Jacobi function values."""
    samples = list(cases("rectmap_private", "cases_ellipkkp")) + list(cases("rectmap_private", "cases_ellipjc"))
    lengths = wp.array([x["L"][0] for x, *_ in samples], dtype=wp.float64, device=device)
    points = as_complex([x.get("u", [0])[0] for x, *_ in samples], device)
    result = wp.empty((len(samples), 4), dtype=wp.vec2d, device=device)
    wp.launch(_elliptic_kernel, len(samples), inputs=[lengths, points, result], device=device)
    for row, (_, expected, tol, desc) in zip(to_numpy(result), samples):
        if "K" in expected:
            actual = [row[0].real, row[0].imag]
            keys = ("K", "Kp")
        else:
            actual = row[1:]
            keys = ("sn", "cn", "dn")
        np.testing.assert_allclose(actual, [expected[key][0] for key in keys], atol=tol, rtol=0, err_msg=desc)
