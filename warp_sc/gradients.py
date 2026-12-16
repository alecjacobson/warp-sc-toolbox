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
