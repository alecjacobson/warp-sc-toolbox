# Batched annulus maps

`AnnulusBatch` solves the map from `u < |z| < 1` to a bounded polygonal domain with one hole. Each pair contains two simple, counterclockwise polygons. Supply flat `wp.vec2d` arrays on one device, without duplicate closing vertices. The hole must be strictly inside the outer polygon. Sizes may vary across both contours and instances.

```python
import warp as wp
import warp_sc as sc

outer = sc.as_complex([0, 2, 2 + 2j, 2j])
inner = sc.as_complex([0.5 + 0.5j, 1.5 + 0.5j, 1.5 + 1.5j, 0.5 + 1.5j])
batch = sc.AnnulusBatch([(outer, inner)], order=8)
points = sc.as_complex([0.25 + 0.25j, 1.75 + 1j])
result = wp.empty_like(points)

@wp.kernel(enable_backward=False)
def inverse_kernel(
    work: wp.array[sc.AnnulusWork],
    solved: wp.array[bool],
    points: wp.array[wp.vec2d],
    result: wp.array[wp.vec2d],
):
    i = wp.tid()
    if solved[0]:
        result[i] = sc.annulus_inverse_map(work[0].data, points[i])
    else:
        result[i] = wp.vec2d(wp.float64(wp.nan), wp.float64(wp.nan))

def run():
    solved = batch.solve(tol=1e-10, maxiter=50)
    wp.launch(inverse_kernel, points.size, inputs=[batch.work, solved, points, result])

run()
print(batch.diagnostics.numpy(), sc.to_numpy(result))
```

The last outer vertex corresponds to 1. Read the radius from `work[b].data.theta[0].u` in a kernel. Use the same `AnnulusData` with `annulus_map`, `annulus_derivative` or `annulus_inverse_map`. Failed inverse queries, including exact polygon vertices, return NaN. Check the solve status before any query.

## Call the solver from a kernel

```python
@wp.kernel(enable_backward=False)
def solve_kernel(work: wp.array[sc.AnnulusWork], status: wp.array[bool]):
    b, lane = wp.tid()
    ok = sc.tile_solve_annulus(work[b], lane, wp.float64(1e-10), 50)
    if lane == 0:
        status[b] = ok

wp.launch_tiled(solve_kernel, dim=len(batch.maps), inputs=[batch.work, batch.status], block_dim=32)
```

Launch one tile per problem. Every lane must participate. All lanes receive the same flag and can use the map immediately on success. For large query arrays, use a separate launch with one point per thread.

On CUDA, warm up `run()`, capture it in a `wp.ScopedCapture()` context and replay the graph after changing boundary or query coordinates in place. Keep the batch alive and array sizes fixed. Each solve reconstructs the geometry, quadrature rules and initial guess on device. The solver is forward only.

## Convergence and limits

The FP64 Newton solver shares the initial guess, theta products, quadrature and residual equations with `AnnulusMap`. It distributes edges and finite difference columns across the tile. One lane performs pivoted Gaussian elimination. For a total of N boundary vertices, the dense workspace grows as O(N²) and each Newton step costs O(N³) at fixed quadrature cost per edge factor. This schedule targets batches of modest polygons. For highly crowded maps Newton can fail even if the direct Broyden solver succeeds. Distinct convergence criteria can also lead to small differences in converged values.

`tol` bounds the Euclidean norm of the side and bridge residuals in polygon units. Query accuracy also depends on quadrature, scaling and conditioning. Each `batch.diagnostics` record reports the termination code, number of accepted steps (`iterations`), last accepted residual norm (`error`) and smallest adjacent prevertex chord (`min_gap`). On failure, the radius and multiplier become NaN.

| Code | Meaning |
|---|---|
| 0 | Converged |
| 1 | Invalid geometry, settings or quadrature initialization |
| 2 | Iteration limit reached |
| 3 | Unresolved prevertex spacing in a perturbed map |
| 4 | Nonfinite arithmetic or singular linear system |
| 5 | No decrease found in 32 backtracking trials |
