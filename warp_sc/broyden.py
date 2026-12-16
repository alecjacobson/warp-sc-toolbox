"""Broyden's method with a hook step or line search, following SC Toolbox nesolve."""

import math
from functools import cache

import warp as wp

from .core import EPS, D


@wp.func
def neqrdcmp(matrix: wp.array2d[D], factors: wp.array[D], diagonal: wp.array[D]):
    """Factor a square matrix in place into Householder vectors and the upper triangle of R."""
    n = diagonal.shape[0]
    singular = bool(False)
    for k in range(n - 1):
        # The toolbox scales the active column by its largest signed entry.
        eta = matrix[k, k]
        for i in range(k + 1, n):
            eta = wp.max(eta, matrix[i, k])
        if eta == D(0):
            factors[k] = D(0)
            diagonal[k] = D(0)
            singular = True
            continue
        length = D(0)
        for i in range(k, n):
            matrix[i, k] /= eta
            length += matrix[i, k] * matrix[i, k]
        sigma = wp.sqrt(length)
        if matrix[k, k] < D(0):
            sigma = -sigma
        matrix[k, k] += sigma
        factors[k] = sigma * matrix[k, k]
        diagonal[k] = -eta * sigma
        for j in range(k + 1, n):
            tau = D(0)
            for i in range(k, n):
                tau += matrix[i, k] * matrix[i, j]
            tau /= factors[k]
            for i in range(k, n):
                matrix[i, j] -= tau * matrix[i, k]
    diagonal[n - 1] = matrix[n - 1, n - 1]
    factors[n - 1] = D(0)
    return singular


@wp.func
def nechdcmp(h: wp.array2d[D], maxoff: D, lower: wp.array2d[D]):
    """Compute the modified Cholesky factor and return the largest diagonal augmentation."""
    n = h.shape[0]
    min_diag = wp.sqrt(wp.sqrt(EPS)) * maxoff
    min_positive = D(0)
    scale = maxoff
    if maxoff == D(0):
        for i in range(n):
            scale = wp.max(scale, h[i, i])
        scale = wp.sqrt(scale)
        min_positive = wp.sqrt(EPS) * scale
    largest = D(0)
    for j in range(n):
        for i in range(j):
            lower[i, j] = D(0)
        bound = D(0)
        for i in range(j, n):
            entry = h[j, i]
            for k in range(j):
                entry -= lower[j, k] * lower[i, k]
            lower[i, j] = entry
            if i > j:
                bound = wp.max(bound, wp.abs(entry))
        if scale > D(0):
            bound = wp.max(min_diag, bound / scale)
        if lower[j, j] > bound * bound:
            lower[j, j] = wp.sqrt(lower[j, j])
        else:
            bound = wp.max(bound, min_positive)
            largest = wp.max(largest, bound * bound - lower[j, j])
            lower[j, j] = bound
        for i in range(j + 1, n):
            lower[i, j] /= lower[j, j]
    return largest


@wp.func
def _dot(a: wp.array[D], b: wp.array[D]):
    result = D(0)
    for i in range(a.shape[0]):
        result += a[i] * b[i]
    return result


@wp.func
def _max_abs(a: wp.array[D]):
    result = D(0)
    for i in range(a.shape[0]):
        if not wp.isfinite(a[i]):
            return D(wp.inf)
        result = wp.max(result, wp.abs(a[i]))
    return result


@wp.struct
class _Work:
    jac: wp.array2d[D]
    qr: wp.array2d[D]
    hessian: wp.array2d[D]
    lower: wp.array2d[D]
    factors: wp.array[D]
    diagonal: wp.array[D]
    gradient: wp.array[D]
    newton: wp.array[D]
    step: wp.array[D]
    trial: wp.array[D]
    current_f: wp.array[D]
    trial_f: wp.array[D]
    saved: wp.array[D]
    saved_f: wp.array[D]
    work: wp.array[D]


@wp.func
def _forward(lower: wp.array2d[D], rhs: wp.array[D], out: wp.array[D]):
    for i in range(rhs.shape[0]):
        value = rhs[i]
        for j in range(i):
            value -= lower[i, j] * out[j]
        out[i] = value / lower[i, i]


@wp.func
def _negative_solve(lower: wp.array2d[D], rhs: wp.array[D], out: wp.array[D]):
    _forward(lower, rhs, out)
    for i in range(rhs.shape[0] - 1, -1, -1):
        value = -out[i]
        for j in range(i + 1, rhs.shape[0]):
            value -= lower[j, i] * out[j]
        out[i] = value / lower[i, i]


@wp.func
def _model(w: _Work):
    # Form J^T f and solve J s = -f using the same QR model as nesolve.
    n = w.newton.shape[0]
    for j in range(n):
        g = D(0)
        for i in range(n):
            g += w.jac[i, j] * w.current_f[i]
            w.qr[i, j] = w.jac[i, j]
        w.gradient[j] = g
        w.newton[j] = -w.current_f[j]
    singular = neqrdcmp(w.qr, w.factors, w.diagonal)
    if singular or w.diagonal[n - 1] == D(0):
        # Regularize nearly rank-deficient normal equations.
        norm = D(0)
        for i in range(n):
            row = D(0)
            for j in range(n):
                entry = D(0)
                for k in range(n):
                    entry += w.jac[k, i] * w.jac[k, j]
                w.hessian[i, j] = entry
                row += wp.abs(entry)
            norm = wp.max(norm, row)
        shift = wp.sqrt(D(n) * EPS) * norm
        for i in range(n):
            w.hessian[i, i] += shift
        nechdcmp(w.hessian, D(0), w.lower)
        _negative_solve(w.lower, w.gradient, w.newton)
    else:
        for j in range(n - 1):
            tau = D(0)
            for i in range(j, n):
                tau += w.qr[i, j] * w.newton[i]
            tau /= w.factors[j]
            for i in range(j, n):
                w.newton[i] -= tau * w.qr[i, j]
        for i in range(n - 1, -1, -1):
            value = w.newton[i]
            for j in range(i + 1, n):
                value -= w.qr[i, j] * w.newton[j]
            w.newton[i] = value / w.diagonal[i]
            w.lower[i, i] = w.diagonal[i]
            for j in range(i):
                w.lower[i, j] = w.qr[j, i]
        for i in range(n):
            for j in range(n):
                entry = D(0)
                for k in range(wp.min(i, j) + 1):
                    entry += w.lower[i, k] * w.lower[j, k]
                w.hessian[i, j] = entry
    _forward(w.lower, w.newton, w.work)
    return -_dot(w.work, w.work) / wp.sqrt(_dot(w.newton, w.newton))


@wp.func
def _quadratic(w: _Work, v: wp.array[D]):
    result = D(0)
    for i in range(v.shape[0]):
        entry = D(0)
        for j in range(v.shape[0]):
            entry += w.hessian[i, j] * v[j]
        result += entry * v[i]
    return result


@wp.func
def _hook(w: _Work, radius: D, newton_length: D, initial_slope: D, trust: wp.vec4d):
    # Update the Marquardt parameter for a step within the current trust radius.
    n = w.step.shape[0]
    mu = trust[0]
    if mu > D(0):
        mu -= (trust[2] + trust[1]) / radius * ((trust[1] - radius + trust[2]) / trust[3])
    low = -(newton_length - radius) / initial_slope
    high = wp.sqrt(_dot(w.gradient, w.gradient)) / radius
    for _ in range(64):
        if mu < low or mu > high:
            mu = wp.max(wp.sqrt(low * high), high * D(0.001))
        for i in range(n):
            w.qr[i, i] = w.hessian[i, i] + mu
            for j in range(i + 1, n):
                w.qr[i, j] = w.hessian[i, j]
        nechdcmp(w.qr, D(0), w.lower)
        _negative_solve(w.lower, w.gradient, w.step)
        length = wp.sqrt(_dot(w.step, w.step))
        _forward(w.lower, w.step, w.work)
        slope = -_dot(w.work, w.work) / length
        if (length >= D(0.75) * radius and length <= D(1.5) * radius) or high <= low:
            return wp.vec4d(mu, radius, length - radius, slope)
        low = wp.max(low, mu - (length - radius) / slope)
        if length < radius:
            high = mu
        mu -= (length / radius) * ((length - radius) / slope)
    return wp.vec4d(D(wp.nan))


@wp.func
def _broyden_update(w: _Work, x: wp.array[D], eta: D):
    n = x.shape[0]
    for i in range(n):
        w.step[i] = w.trial[i] - x[i]
    denom = _dot(w.step, w.step)
    if denom > D(0):
        for i in range(n):
            diff = w.trial_f[i] - w.current_f[i]
            for j in range(n):
                diff -= w.jac[i, j] * w.step[j]
            if wp.abs(diff) >= eta * (wp.abs(w.trial_f[i]) + wp.abs(w.current_f[i])):
                for j in range(n):
                    w.jac[i, j] += (diff / denom) * w.step[j]


@cache
def finite_jacobian(residual, state_type):
    """Specialize the toolbox forward-difference Jacobian for a Warp residual and its state."""

    @wp.func
    def nefdjac(state: state_type, x: wp.array[D], f: wp.array[D], eta: D, trial_f: wp.array[D], jac: wp.array2d[D]):
        n = x.shape[0]
        for j in range(n):
            original = x[j]
            h = wp.sqrt(eta) * wp.max(D(1), wp.abs(original))
            if original < D(0):
                h = -h
            x[j] = original + h
            actual = x[j] - original
            residual(state, x, trial_f)
            x[j] = original
            for i in range(n):
                jac[i, j] = (trial_f[i] - f[i]) / actual

    return nefdjac


@cache
def _solver(residual, state_type):
    nefdjac = finite_jacobian(residual, state_type)

    @wp.kernel(module="unique", enable_backward=False)
    def broyden_kernel(
        state: state_type,
        x: wp.array[D],
        w: _Work,
        tol: D,
        maxiter: int,
        method: int,
        eta: D,
        identity: bool,
        step_tol: D,
        error: wp.array[D],
    ):
        n = x.shape[0]
        radius = D(-1)
        maximum = D(1000) * wp.max(D(1), wp.sqrt(_dot(x, x)))
        trust = wp.vec4d()
        residual(state, x, w.current_f)
        cost = D(0.5) * _dot(w.current_f, w.current_f)
        if _max_abs(w.current_f) <= D(0.01) * tol:
            error[0] = _max_abs(w.current_f)
            return
        refresh = bool(True)
        for iteration in range(maxiter):
            if not wp.isfinite(cost):
                break
            if refresh:
                if iteration == 0 and identity:
                    for i in range(n):
                        for j in range(n):
                            w.jac[i, j] = D(0)
                        w.jac[i, i] = D(1)
                else:
                    nefdjac(state, x, w.current_f, eta, w.trial_f, w.jac)
                radius = -D(1)
                trust = wp.vec4d()
            slope = _model(w)
            length = wp.sqrt(_dot(w.newton, w.newton))
            if length == D(0) or not wp.isfinite(length):
                break
            if method == 2 and radius < D(0):
                alpha = _dot(w.gradient, w.gradient)
                radius = wp.min(alpha * wp.sqrt(alpha) / _quadratic(w, w.gradient), maximum)
            scalar = wp.min(D(1), maximum / length)
            mode = int(4)
            saved_cost = D(0)
            old_scalar = D(0)
            old_value = D(0)
            success = bool(False)
            for backtrack in range(64):
                use_newton = length <= D(1.5) * radius
                if method == 1:
                    for i in range(n):
                        w.step[i] = scalar * w.newton[i]
                elif use_newton:
                    radius = wp.min(radius, length)
                    trust = wp.vec4d()
                    for i in range(n):
                        w.step[i] = w.newton[i]
                else:
                    trust = _hook(w, radius, length, slope, trust)
                    if not wp.isfinite(trust):
                        break
                for i in range(n):
                    w.trial[i] = x[i] + w.step[i]
                residual(state, w.trial, w.trial_f)
                value = D(0.5) * _dot(w.trial_f, w.trial_f)
                linear = _dot(w.gradient, w.step)
                diff = value - cost
                if method == 1:
                    # Quadratic interpolation on the first reduction, cubic on subsequent ones.
                    if diff <= D(1e-4) * linear:
                        success = True
                        cost = value
                        break
                    proposed = D(0.5) * scalar
                    if wp.isfinite(value):
                        initial = linear / scalar
                        if backtrack == 0:
                            proposed = -initial * scalar * scalar / (D(2) * (diff - linear))
                        else:
                            first = (diff - linear) / (scalar * scalar)
                            second = (old_value - cost - old_scalar * initial) / (old_scalar * old_scalar)
                            cubic = (first - second) / (scalar - old_scalar)
                            quad = first - cubic * scalar
                            if cubic == D(0):
                                proposed = -initial / (D(2) * quad)
                            else:
                                proposed = (-quad + wp.sqrt(quad * quad - D(3) * cubic * initial)) / (D(3) * cubic)
                    old_value = value
                    old_scalar = scalar
                    scalar = wp.clamp(proposed, D(0.1) * scalar, D(0.5) * scalar)
                    continue
                if mode == 3 and (not wp.isfinite(value) or value >= saved_cost or diff > D(1e-4) * linear):
                    for i in range(n):
                        w.trial[i] = w.saved[i]
                        w.trial_f[i] = w.saved_f[i]
                    radius *= D(0.5)
                    cost = saved_cost
                    success = True
                    break
                if diff >= D(1e-4) * linear or not wp.isfinite(value):
                    reduction = D(0.1) * radius
                    if wp.isfinite(value):
                        reduction = -linear * wp.sqrt(_dot(w.step, w.step)) / (D(2) * (diff - linear))
                    radius = wp.clamp(reduction, D(0.1) * radius, D(0.5) * radius)
                    mode = 2
                    continue
                predicted = linear + D(0.5) * _quadratic(w, w.step)
                accurate = wp.abs(predicted - diff) <= D(0.1) * wp.abs(diff) or diff <= linear
                if mode != 2 and accurate and not use_newton and radius <= D(0.99) * maximum:
                    mode = 3
                    saved_cost = value
                    for i in range(n):
                        w.saved[i] = w.trial[i]
                        w.saved_f[i] = w.trial_f[i]
                    radius = wp.min(D(2) * radius, maximum)
                    continue
                if diff >= D(0.1) * predicted:
                    radius *= D(0.5)
                elif diff <= D(0.75) * predicted:
                    radius = wp.min(D(2) * radius, maximum)
                cost = value
                success = True
                break
            if not success:
                if refresh:
                    break
                refresh = True
                continue
            relative = D(0)
            for i in range(n):
                relative = wp.max(relative, wp.abs(w.trial[i] - x[i]) / wp.max(wp.abs(w.trial[i]), D(1)))
            if relative <= step_tol and _max_abs(w.trial_f) > tol:
                if refresh:
                    break
                refresh = True
                cost = D(0.5) * _dot(w.current_f, w.current_f)
                continue
            _broyden_update(w, x, eta)
            for i in range(n):
                x[i] = w.trial[i]
                w.current_f[i] = w.trial_f[i]
            if _max_abs(w.current_f) <= tol:
                break
            refresh = False
        error[0] = _max_abs(w.current_f)

    return broyden_kernel


def nesolve(residual, state, x, tol=1e-11, maxiter=100, method=2, digits=0, identity=False, step_tol=None):
    """Solve a square nonlinear system in place by Broyden iteration on x's device.

    Args:
        residual: Warp function writing the residual vector given (state, x, out).
        state: User data passed through to each residual evaluation.
        x: One-dimensional FP64 Warp array holding the initial guess and final root.
        tol: Absolute tolerance for the largest residual component.
        maxiter: Maximum accepted iterations, including Jacobian restarts.
        method: Use 2 for a trust-region hook step, 1 for a backtracking line search.
        digits: Estimated decimal digits of residual precision, or zero for machine precision.
        identity: Start with an identity approximation to the Jacobian.
        step_tol: Minimum relative step before refreshing a secant approximation.

    Raises:
        ArithmeticError: If the solve terminates before satisfying the residual tolerance.
    """
    if x.dtype != D or x.ndim != 1:
        raise TypeError("Expected a one-dimensional Warp float64 array")
    if method not in (1, 2):
        raise ValueError("Expected method 1 (line search) or 2 (hook step)")
    if tol <= 0 or not math.isfinite(tol) or maxiter < 1:
        raise ValueError("Require finite positive tolerance and a positive iteration limit")
    if digits != 0 and digits < 2:
        raise ValueError("Residual precision must be at least two digits")
    if x.size == 0:
        return
    eps = 2.220446049250313e-16
    eta = max(10.0 ** (-digits), eps) if digits else eps
    if step_tol is None:
        step_tol = eps ** (2 / 3)
    if step_tol <= 0 or not math.isfinite(step_tol):
        raise ValueError("Expected a positive finite step tolerance")
    state_type = state._cls if hasattr(state, "_cls") else type(state)
    w = _Work()
    for field in ("jac", "qr", "hessian", "lower"):
        setattr(w, field, wp.empty((x.size, x.size), dtype=D, device=x.device))
    for field in (
        "factors",
        "diagonal",
        "gradient",
        "newton",
        "step",
        "trial",
        "current_f",
        "trial_f",
        "saved",
        "saved_f",
        "work",
    ):
        setattr(w, field, wp.empty_like(x))
    error = wp.empty(1, dtype=D, device=x.device)
    wp.launch(
        _solver(residual, state_type),
        1,
        inputs=[state, x, w, tol, maxiter, method, eta, identity, step_tol, error],
        device=x.device,
    )
    norm = error.numpy()[0]
    if not norm <= tol:
        raise ArithmeticError(f"Broyden iteration failed with maximum residual {norm:.4g} above {tol:.4g}")
