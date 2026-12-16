"""Reference values for the nonlinear solver and its linear algebra."""

import numpy as np
import pytest
import warp as wp

from warp_sc.broyden import finite_jacobian, nechdcmp, neqrdcmp, nesolve
from warp_sc.core import D

from .golden import cases


@wp.kernel(enable_backward=False)
def _qr_kernel(a: wp.array2d[D], factors: wp.array[D], diagonal: wp.array[D], singular: wp.array[bool]):
    singular[0] = neqrdcmp(a, factors, diagonal)


@wp.kernel(enable_backward=False)
def _cholesky_kernel(h: wp.array2d[D], maxoff: D, lower: wp.array2d[D], shift: wp.array[D]):
    shift[0] = nechdcmp(h, maxoff, lower)


@wp.func
def _example(which: int, x: wp.array[D], out: wp.array[D]):
    if which == 0:
        out[0] = x[0] * x[0] + x[1] - D(2)
        out[1] = x[0] - x[1] * x[1] + D(1)
    elif which == 2:
        out[0] = x[0] * x[0] - D(1)
        out[1] = x[1] * x[1] - D(4)
    elif which == 3:
        out[0] = x[0] + x[1] - D(1)
        out[1] = x[1] + x[2] - D(2)
        out[2] = x[0] * x[2] - D(0.5)
    else:
        out[0] = D(1)


_jacobian = finite_jacobian(_example, int)


@wp.kernel(enable_backward=False)
def _jacobian_kernel(x: wp.array[D], f: wp.array[D], trial: wp.array[D], jac: wp.array2d[D], eta: D):
    _jacobian(0, x, f, eta, trial, jac)


@pytest.mark.parametrize("device", wp.get_devices())
def test_qr(device):
    """Compare the encoded Householder vectors, diagonal and singularity flag."""
    for x, y, tol, desc in cases("nesolve", "cases_neqrdcmp"):
        a = wp.array(x["A"], dtype=D, device=device)
        factors = wp.empty(a.shape[0], dtype=D, device=device)
        diagonal = wp.empty_like(factors)
        singular = wp.empty(1, dtype=bool, device=device)
        wp.launch(_qr_kernel, 1, inputs=[a, factors, diagonal, singular], device=device)
        for value, key in [(a, "M"), (factors, "M1"), (diagonal, "M2"), (singular, "sing")]:
            np.testing.assert_allclose(value.numpy(), y[key], atol=tol, rtol=0, err_msg=desc)


@pytest.mark.parametrize("device", wp.get_devices())
def test_cholesky(device):
    """Check the modified Cholesky factor including an indefinite input."""
    for x, y, tol, desc in cases("nesolve", "cases_nechdcmp"):
        h = wp.array(x["H"], dtype=D, device=device)
        lower = wp.empty_like(h)
        shift = wp.empty(1, dtype=D, device=device)
        wp.launch(_cholesky_kernel, 1, inputs=[h, x["maxoffl"][0], lower, shift], device=device)
        np.testing.assert_allclose(lower.numpy(), y["L"], atol=tol, rtol=0, err_msg=desc)
        np.testing.assert_allclose(shift.numpy(), y["mu"], atol=tol, rtol=0, err_msg=desc)


@pytest.mark.parametrize("device", wp.get_devices())
def test_finite_difference(device):
    """Check the raw zero-step golden cases and the analytic Jacobian at a nonzero step."""
    for x, y, tol, desc in cases("nesolve", "cases_nefdjac"):
        point = wp.array(x["x"], dtype=D, device=device)
        f = wp.array(x["F"], dtype=D, device=device)
        trial = wp.empty_like(f)
        jac = wp.empty((2, 2), dtype=D, device=device)
        wp.launch(_jacobian_kernel, 1, inputs=[point, f, trial, jac, 0.0], device=device)
        np.testing.assert_array_equal(np.isfinite(jac.numpy()), np.isfinite(y["J"]), err_msg=desc)
        wp.launch(_jacobian_kernel, 1, inputs=[point, f, trial, jac, 1e-14], device=device)
        np.testing.assert_allclose(
            jac.numpy(), [[2 * x["x"][0], 1], [1, -2 * x["x"][1]]], atol=tol, rtol=0, err_msg=desc
        )


@pytest.mark.parametrize("device", wp.get_devices())
def test_broyden(device):
    """Match roots obtained using either globalization strategy and detect failure."""
    for x, y, tol, desc in cases("nesolve", "cases_nesolve"):
        root = wp.array(x["x0"], dtype=D, device=device)
        nesolve(_example, root.size, root, tol=x["details"][7], method=int(x["details"][1]))
        np.testing.assert_allclose(root.numpy(), y["xf"], atol=tol, rtol=0, err_msg=desc)
    with pytest.raises(ArithmeticError):
        nesolve(_example, 1, wp.zeros(1, dtype=D, device=device))
