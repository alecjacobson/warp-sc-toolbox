"""Dense Newton solves for square systems supplied as Warp residual functions."""

from functools import cache
import math
import warp as wp

from .core import D


@wp.func
def _norm2(f: wp.array[D]):
    result = D(0.0)
    for i in range(f.shape[0]):
        result += f[i] * f[i]
    return result


@wp.func
def linear_solve(a: wp.array2d[D], b: wp.array[D]):
    """Solve Ax=b in place by Gaussian elimination with partial pivoting."""
    n = b.shape[0]
    for k in range(n):
        p = int(k)
        for i in range(k + 1, n):
            if wp.abs(a[i, k]) > wp.abs(a[p, k]):
                p = i
        if wp.abs(a[p, k]) == D(0.0) or not wp.isfinite(a[p, k]):
            return False
        if p != k:
            for j in range(k, n):
                element = a[p, j]
                a[p, j] = a[k, j]
                a[k, j] = element
            rhs = b[p]
            b[p] = b[k]
            b[k] = rhs
        for i in range(k + 1, n):
            factor = a[i, k] / a[k, k]
            for j in range(k + 1, n):
                a[i, j] -= factor * a[k, j]
            b[i] -= factor * b[k]
    for i in range(n - 1, -1, -1):
        value = b[i]
        for j in range(i + 1, n):
            value -= a[i, j] * b[j]
        b[i] = value / a[i, i]
    return True


@cache
def _solver(residual, state_type):
    # Each instance gets its own mutable state. Keep the complete line search,
    # Jacobian construction and pivoting on the selected device.
    @wp.kernel(module="unique", enable_backward=False)
    def solve_kernel(
        state: state_type,
        x: wp.array[D],
        f: wp.array[D],
        trial: wp.array[D],
        delta: wp.array[D],
        jac: wp.array2d[D],
        tol: D,
        maxiter: int,
        error: wp.array[D],
    ):
        n = x.shape[0]
        residual(state, x, f)
        cost = _norm2(f)
        for iteration in range(maxiter):
            if cost <= tol * tol or not wp.isfinite(cost):
                break
            for j in range(n):
                old = x[j]
                h = D(1.4901161193847656e-8) * wp.max(D(1.0), wp.abs(old))
                x[j] = old + h
                residual(state, x, trial)
                x[j] = old
                for i in range(n):
                    jac[i, j] = (trial[i] - f[i]) / h
            for i in range(n):
                delta[i] = -f[i]
            if not linear_solve(jac, delta):
                break
            step = D(1.0)
            for i in range(n):
                if wp.abs(delta[i]) * step > D(8.0):
                    step = D(8.0) / wp.abs(delta[i])
            accepted = bool(False)
            for backtrack in range(32):
                for i in range(n):
                    trial[i] = x[i] + step * delta[i]
                residual(state, trial, f)
                new_cost = _norm2(f)
                if new_cost < cost:
                    for i in range(n):
                        x[i] = trial[i]
                    cost = new_cost
                    accepted = True
                    break
                step *= D(0.5)
            if not accepted:
                break
        error[0] = wp.sqrt(cost)

    return solve_kernel


def solve(residual, state, x, tol=1.0e-11, maxiter=100):
    """Solve in place, raising ArithmeticError if the residual norm exceeds tolerance.

    Supply a Warp function taking (state, x, out) and writing every residual
    component. The initial guess x must be a one-dimensional FP64 Warp array.
    """
    if x.dtype != D or x.ndim != 1:
        raise TypeError("Expected a one-dimensional Warp float64 array")
    if tol <= 0 or not math.isfinite(tol) or maxiter < 1:
        raise ValueError("Require finite positive tolerance and a positive iteration limit")
    if x.size == 0:
        return
    state_type = state._cls if hasattr(state, "_cls") else type(state)
    kernel = _solver(residual, state_type)
    work = [wp.empty_like(x) for _ in range(3)]
    jac = wp.empty((x.size, x.size), dtype=D, device=x.device)
    error = wp.empty(1, dtype=D, device=x.device)
    wp.launch(kernel, 1, inputs=[state, x, *work, jac, tol, maxiter, error], device=x.device)
    norm = error.numpy()[0]
    if not norm <= tol:
        raise ArithmeticError(f"Newton solve failed: residual norm {norm:.4g} exceeds {tol:.4g}")
