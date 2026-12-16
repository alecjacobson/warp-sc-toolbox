# Shape derivatives

Use `MapSensitivity` for a solved `DiskMap`, `HplMap` or `ExterMap` with finite polygon vertices. The map must use geometric angles and have no flat corners or slits. These FP64 routines target small polygons. The existing `DiskSensitivity` and `disk_*` query functions remain available for disk maps.

## Move the vertices

Supply a complex velocity per vertex in `m.polygon.vertex` order. This also applies to exterior maps, whose internal traversal runs clockwise. Keep the original map and its normalization fixed throughout the calculation.

```python
import numpy as np
import warp as wp
import warp_sc as sc
from warp_sc.sensitivity import MapSensitivity

m = sc.HplMap(sc.Polygon([4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j]), tol=1e-12)
factor = MapSensitivity(m)
velocity = np.zeros_like(m.polygon.vertex)
velocity[1] = 0.4 + 0.7j
variation = factor.direction(velocity)

z = np.array([0.21 + 0.3j, 1.6j])
w = m.eval(z)
image_change = variation.eval(z)
preimage_change = variation.evalinv(w)
parameter_change = variation.data.dy.numpy()
```

The forward derivative holds the canonical points fixed. The inverse derivative holds the physical points fixed. Query regular interior points. Stay away from corners, the real axis for half-plane maps and the pole at zero for exterior maps. Invalid queries return NaN.

## Pull a parameter gradient back to the vertices

`factor.parameters` exposes the solved real log-gap vector on the map device. Treat it as read-only. For a polygon with N vertices it has N − 3 components for the disk and half-plane and N − 1 for the exterior. For example, take the loss to be half the squared norm of the parameter vector. Its gradient with respect to that vector is the vector itself.

```python
adjoint = factor.parameter_vjp(factor.parameters)
gradient = adjoint.numpy()
loss_change = np.vdot(gradient, velocity).real
np.testing.assert_allclose(loss_change, factor.parameters.numpy() @ parameter_change,
                           rtol=1e-6, atol=1e-7)
```

The real part of each gradient entry is the derivative with respect to the vertex x coordinate. Its imaginary part is the derivative with respect to y. Supply any flat real cotangent matching the parameter vector. This pullback accounts for dependence through the log-gap parameters. A loss depending explicitly on vertex positions, the complex multiplier or query values also needs those contributions.

## Call from Warp kernels

Each thread can evaluate its own query using one shared variation. A parameter pullback writes a private workspace and requires one thread per independent adjoint.

```python
from warp_sc.sensitivity import (
    MapVariationData, ParameterAdjointData, map_shape_jvp,
    map_inverse_shape_jvp, parameter_vjp,
)

@wp.kernel(enable_backward=False)
def query_kernel(v: MapVariationData, z: wp.array[wp.vec2d], w: wp.array[wp.vec2d],
                 df: wp.array[wp.vec2d], dz: wp.array[wp.vec2d], ok: wp.array[bool]):
    i = wp.tid()
    df[i] = map_shape_jvp(v, z[i])
    change, valid = map_inverse_shape_jvp(v, w[i])
    dz[i] = change
    ok[i] = valid

@wp.kernel(enable_backward=False)
def pullback_kernel(a: ParameterAdjointData, seed: wp.array[wp.float64], ok: wp.array[bool]):
    ok[0] = parameter_vjp(a, seed)
```

Pass `variation.data` to the query kernel. Launch the pullback kernel with dimension one and `adjoint.data`. The vertex gradients appear in `adjoint.data.dw`, a flat `wp.vec2d` array.

Construct the factor, variations and adjoints before graph capture. Construction allocates buffers and reads status from the device. Warm up the kernels, then capture `variation.update(dw)`, `adjoint.update(seed)` and downstream kernels. The updates accept device arrays, reuse storage and run asynchronously. Supply a flat `wp.vec2d` array for `dw` and a flat `wp.float64` array for `seed`. Keep all objects and arrays alive and overwrite input data in place before replay. A zero `data.status[0]` signals success. Invalid inputs produce status 3 and numerical failures produce status 4. Failed updates invalidate their outputs with NaNs. See the [capture test](../tests/test_sensitivity_maps.py).

## Numerical method and limits

Let F(y, w) be the parameter residual at solved log gaps y and vertices w. The factor caches a pivoted LU decomposition of the parameter Jacobian. Each direction solves

```text
F_y dy = −F_w dw.
```

The first parameter pullback also caches the vertex partials. Each cotangent s uses the same factorization to solve

```text
F_yᵀ λ = s
gradient = −F_wᵀ λ.
```

Centered differences approximate the partials of the residual and the directional change of the forward integral. The default relative step is `1e-5`, scaled by the shortest edge in vertex space. The inverse derivative follows by implicit differentiation of the forward map. The two ways of computing a directional loss can differ slightly because one samples a direction and the other samples individual coordinates.

Use tighter map tolerances than the changes of interest. Crowded prevertices, near-singular Jacobians and large translations compared with the shortest edge can reduce accuracy. Rebuild the factor when the map changes. Dense storage grows quadratically in N at fixed quadrature order. This explicit first-order API operates independently of Warp Tape. The fixed-map Tape rules handle derivatives with respect to query coordinates.

## Accelerated inverse queries

The same Warp Tape used for [ordinary point derivatives](../tests/test_gradients.py) accepts the [accelerated FP64 disk inverses](disk_inverses.md) inside a user kernel. The series and table both require a bounded convex polygon. For a nonconvex disk target, use `inverse_map` on the solved map. [Rectangle acceleration](rectangle_inverses.md) also supports simple nonconvex targets. Treat the prepared series or table as fixed for the whole forward and backward pass. Use regular interior points away from acceptance thresholds. Check the status flag and mask rejected outputs. A rejected query with nonzero adjoint contributes NaN, while a masked query contributes zero.

| Query | Derivative with respect to the polygon point |
|---|---|
| `series_inverse` | Reciprocal slope of the accepted polynomial at the returned root, including its complex multiplier. A full-degree retry uses the full slope |
| `lookup_inverse` | Two real partial derivatives of the actual bicubic interpolant, scaled by the grid spacing |
| `refine_inverse` | Reciprocal derivative of the solved map, including when the table supplies no suitable seed |
| `rect_cauchy_inverse` | Complex derivative of the barycentric quotient at the input point |
| `rect_cauchy_refined` | Reciprocal rectangle map derivative at the converged preimage |

The series and refined derivatives assume a converged inverse. Tightening the series tolerance reduces the allowed forward residual and can cause more rejections. The series derivative excludes the omitted polynomial tail. `refine_inverse` uses the solved map's precision and takes no per-query tolerance. The lookup cell's sampled error is constant within a cell. There is no gradient through discrete cell selection, success flags, stopping decisions, tolerance, map construction or accelerator preparation. See the [finite-difference checks](../tests/test_accelerated_gradients.py) and the [rectangle gradient tests](../tests/test_rect_cauchy.py) for complete caller kernels.
