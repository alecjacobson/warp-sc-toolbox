"""Point adjoints at regular interior points of a fixed, solved map.

For an analytic map, a complex derivative acts on tangent vectors by complex
multiplication. The transpose of that real 2x2 matrix multiplies by the
conjugate. An inverse query uses the reciprocal derivative at the preimage.
Gradients do not propagate into the parameter solve or its stored arrays.
A failed inverse or out-of-domain forward query contributes NaN if its
output has a nonzero adjoint. Masked outputs contribute zero.
"""

# Warp has == for vectors, but no !=. Zero adjoints skip the inverse replay.
# ruff: noqa: SIM201
import warp as wp

from .annulus import AnnulusData, annulus_derivative, annulus_inverse_map, annulus_map
from .canonical import HALF_PLANE, MapData, derivative, forward_map, inverse_from, inverse_map, second_derivative
from .core import EPS, C, D, conj, div, mul
from .crdisk import CrDiskData, crderiv, crinvmap, crmap
from .lookup import DiskInverseData, _basis, _hermite, lookup_inverse, refine_inverse
from .rect_cauchy import RectCauchyData, rect_cauchy_inverse, rect_cauchy_refined
from .series import DiskSeriesData, _series_root, series_inverse
from .strip import StripData, rect_derivative, rect_inverse, rect_map, strip_derivative, strip_inverse, strip_map


@wp.func_grad(forward_map)
def _canonical_grad(m: MapData, x: C, adj: C):
    if not (adj == C()):
        outside = wp.length(x) > D(1) + EPS
        if m.kind == HALF_PLANE:
            outside = x[1] <= -EPS
        if outside or not wp.isfinite(x):
            wp.adjoint[x] += C(D(wp.nan))
        else:
            wp.adjoint[x] += mul(conj(derivative(m, x)), adj)


@wp.func_grad(derivative)
def _derivative_grad(m: MapData, x: C, adj: C):
    if not (adj == C()):
        wp.adjoint[x] += mul(conj(second_derivative(m, x)), adj)


@wp.func_grad(inverse_map)
def _inverse_grad(m: MapData, target: C, adj: C, adj_ok: bool):
    if not (adj == C()):
        preimage, ok = inverse_map(m, target)
        if ok and wp.isfinite(preimage):
            wp.adjoint[target] += div(adj, conj(derivative(m, preimage)))
        else:
            wp.adjoint[target] += C(D(wp.nan))


@wp.func_grad(inverse_from)
def _inverse_from_grad(m: MapData, target: C, initial: C, adj: C, adj_ok: bool):
    # A converged solution is locally independent of its Newton seed.
    if not (adj == C()):
        preimage, ok = inverse_from(m, target, initial)
        if ok and wp.isfinite(preimage):
            wp.adjoint[target] += div(adj, conj(derivative(m, preimage)))
        else:
            wp.adjoint[target] += C(D(wp.nan))


@wp.func_grad(strip_map)
def _strip_grad(s: StripData, point: C, adj: C):
    if not (adj == C()):
        if not wp.isfinite(point) or point[1] <= -EPS or point[1] >= D(1) + EPS:
            wp.adjoint[point] += C(D(wp.nan))
        else:
            wp.adjoint[point] += mul(conj(strip_derivative(s, point)), adj)


@wp.func_grad(strip_inverse)
def _strip_inverse_grad(s: StripData, point: C, adj: C, adj_ok: bool):
    if not (adj == C()):
        preimage, ok = strip_inverse(s, point)
        if ok and wp.isfinite(preimage):
            wp.adjoint[point] += div(adj, conj(strip_derivative(s, preimage)))
        else:
            wp.adjoint[point] += C(D(wp.nan))


@wp.func_grad(rect_map)
def _rect_grad(s: StripData, point: C, adj: C):
    if not (adj == C()):
        if (
            not wp.isfinite(point)
            or wp.abs(point[0]) > s.periods[0][1] + s.tol
            or point[1] < -s.tol
            or point[1] > s.periods[0][2] + s.tol
        ):
            wp.adjoint[point] += C(D(wp.nan))
        else:
            wp.adjoint[point] += mul(conj(rect_derivative(s, point)), adj)


@wp.func_grad(rect_inverse)
def _rect_inverse_grad(s: StripData, point: C, adj: C, adj_ok: bool):
    if not (adj == C()):
        preimage, ok = rect_inverse(s, point)
        if ok and wp.isfinite(preimage):
            wp.adjoint[point] += div(adj, conj(rect_derivative(s, preimage)))
        else:
            wp.adjoint[point] += C(D(wp.nan))


@wp.func_grad(crmap)
def _crdisk_grad(m: CrDiskData, point: C, adj: C):
    if not (adj == C()):
        if not wp.isfinite(point) or wp.length(point) > D(1) + EPS:
            wp.adjoint[point] += C(D(wp.nan))
        else:
            wp.adjoint[point] += mul(conj(crderiv(m, point)), adj)


@wp.func_grad(crinvmap)
def _crdisk_inverse_grad(m: CrDiskData, point: C, adj: C):
    if not (adj == C()):
        preimage = crinvmap(m, point)
        if wp.isfinite(preimage):
            wp.adjoint[point] += div(adj, conj(crderiv(m, preimage)))
        else:
            wp.adjoint[point] += C(D(wp.nan))


@wp.func_grad(annulus_map)
def _annulus_grad(state: AnnulusData, w: C, adj: C):
    if not (adj == C()):
        if not wp.isfinite(w) or wp.length(w) < state.theta[0].u - D(1e-15) or wp.length(w) > D(1) + D(1e-15):
            wp.adjoint[w] += C(D(wp.nan))
        else:
            wp.adjoint[w] += mul(conj(annulus_derivative(state, w)), adj)


@wp.func_grad(annulus_inverse_map)
def _annulus_inverse_grad(state: AnnulusData, z: C, adj: C):
    if not (adj == C()):
        preimage = annulus_inverse_map(state, z)
        if wp.isfinite(preimage):
            wp.adjoint[z] += div(adj, conj(annulus_derivative(state, preimage)))
        else:
            wp.adjoint[z] += C(D(wp.nan))


@wp.func_grad(series_inverse)
def _series_inverse_grad(series: DiskSeriesData, point: C, tol: D, adj: C, adj_ok: bool):
    # Differentiate the polynomial equation at the accepted root. Avoid
    # differentiating Newton iteration counts, line searches or tail tests.
    if not (adj == C()):
        z, ok, degree = _series_root(series, point, tol)
        if ok:
            a = series.coefficients
            slope = C()
            for i in range(degree - 1, -1, -1):
                slope = mul(slope, z) + D(i + 1) * a[i]
            slope = mul(series.constant[0], slope)
            if wp.isfinite(slope) and wp.length_sq(slope) > D(0):
                wp.adjoint[point] += div(adj, conj(slope))
            else:
                wp.adjoint[point] += C(D(wp.nan))
        else:
            wp.adjoint[point] += C(D(wp.nan))


@wp.func
def _basis_derivative(t: D):
    s = D(1) - t
    linear = D(6) * t * s
    return wp.vec4d(-linear, linear, s * (D(1) - D(3) * t), t * (D(3) * t - D(2)))


@wp.func_grad(lookup_inverse)
def _lookup_grad(table: DiskInverseData, point: C, tolerance: D, adj: C, adj_error: D, adj_ok: bool):
    # The sampled error is constant inside a cell. The Hermite approximation
    # need not be conformal, so differentiate the two real directions separately.
    if not (adj == C()):
        _z, _error, valid = lookup_inverse(table, point, tolerance)
        if valid:
            offset = point - table.grid[0]
            h = table.grid[1]
            x = offset[0] / h[0]
            y = offset[1] / h[1]
            i = int(x)
            j = int(y)
            u = x - D(i)
            v = y - D(j)
            dx = _hermite(table, i, j, _basis_derivative(u), _basis(v))
            dy = _hermite(table, i, j, _basis(u), _basis_derivative(v))
            wp.adjoint[point] += C(wp.dot(adj, dx) / h[0], wp.dot(adj, dy) / h[1])
        else:
            wp.adjoint[point] += C(D(wp.nan))


@wp.func_grad(refine_inverse)
def _refine_grad(table: DiskInverseData, point: C, adj: C, adj_ok: bool):
    if not (adj == C()):
        z, ok = refine_inverse(table, point)
        if ok and wp.isfinite(z):
            wp.adjoint[point] += div(adj, conj(derivative(table.mapping, z)))
        else:
            wp.adjoint[point] += C(D(wp.nan))


@wp.func_grad(rect_cauchy_inverse)
def _rect_cauchy_grad(table: RectCauchyData, point: C, adj: C, adj_ok: bool):
    if not (adj == C()):
        z, ok = rect_cauchy_inverse(table, point)
        if ok:
            # Differentiate the rational approximation itself. For z=A/B
            # the quotient rule gives (A' - z B') / B.
            numerator = C()
            denominator = C()
            for i in range(table.z.shape[0]):
                delta = table.w[i] - point
                term = div(table.weights[i], delta)
                numerator += mul(term, div(table.z[i] - z, delta))
                denominator += term
            wp.adjoint[point] += mul(adj, conj(div(numerator, denominator)))
        else:
            wp.adjoint[point] += C(D(wp.nan))


@wp.func_grad(rect_cauchy_refined)
def _rect_cauchy_refined_grad(table: RectCauchyData, point: C, adj: C, adj_ok: bool):
    if not (adj == C()):
        z, ok = rect_cauchy_refined(table, point)
        if ok:
            wp.adjoint[point] += div(adj, conj(rect_derivative(table.mapping, z)))
        else:
            wp.adjoint[point] += C(D(wp.nan))
