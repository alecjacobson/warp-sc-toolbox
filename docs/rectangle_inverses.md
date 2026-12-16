# From a nonconvex polygon to a rectangle

Choose a rectangle map when four boundary vertices should become the four corners. In the toolbox convention, the **forward** map goes from the rectangle to the polygon. The **inverse** takes each polygon point into the rectangle. A strip or half-plane map gives a different output domain.

Use a simple counterclockwise boundary with a positive-width waist. An hourglass is fine. A self-intersecting bow tie or a boundary pinched to a single point falls outside this contract. Supply four distinct **one-based** corner indices in counterclockwise order, starting with a long side. The corners go to `(K, 0)`, `(K, Kp)`, `(-K, Kp)`, `(-K, 0)`. Read `(L, K, Kp)` from `mapping.periods[0]`. If you need coordinates in the unit square, use `((x + K)/(2*K), y/Kp)`. Rescaling the two axes separately generally changes angles.

For example, sample each of two opposing curves at 50 points including both endpoints, then connect corresponding ends with straight segments. Traverse the lower curve left to right, then the upper curve right to left. This gives 100 vertices and corners `(1, 50, 51, 100)`. Each straight end is already represented exactly by its endpoints. Start with `distributed=True` for a single map of this size.

## Choose the inverse

All three methods below are FP64 Warp functions. Each returns a rectangle point and a Boolean. The two accelerated methods work on bounded convex **and concave** targets. They use the boundary of the solved rectangle map. The convexity restriction on the disk series and disk lookup table is specific to those disk accelerators.

| Use case | Call in your kernel | Meaning of success |
|---|---|---|
| A few points, or points on edges | `sc.rect_inverse(mapping, p)` | Direct Newton solve converged or hit a known vertex |
| Large batches of interior points, with accuracy tested on your geometry | `sc.rect_cauchy_inverse(table, p)` | Finite estimate inside the rectangle, **no per-point error bound** |
| Require a forward residual check on each interior point | `sc.rect_cauchy_refined(table, p)` | Newton converged from the estimate or a direct restart, or hit a known vertex |

For a new polygon, start with refinement. To decide if the faster estimate is accurate enough, measure `wp.length(sc.rect_map(mapping, z) - p)` on representative queries, including points near corners and along the waist. Compare rectangle coordinates directly if those are your error metric. A small residual in polygon coordinates can correspond to a larger error in the rectangle near a prevertex. Increasing the boundary quadrature order can help. Validate each new configuration.

## Solve once and query on device

The example uses an hourglass with six vertices. For a single 100-vertex polygon, the [benchmark](../benchmarks/rectangle/README.md) uses the same calls. Substitute your device arrays and labels. For multiple maps, construct one table per batch entry and keep the batch and all tables alive.

```python
import warp as wp
import warp_sc as sc

@wp.kernel
def polygon_to_rectangle(table: sc.RectCauchyData, p: wp.array[wp.vec2d],
                         z: wp.array[wp.vec2d], valid: wp.array[bool]):
    i = wp.tid()
    value, ok = sc.rect_cauchy_refined(table, p[i])
    z[i] = value
    valid[i] = ok

w = sc.as_complex([1-1j, 0.25, 1+1j, -1+1j, -0.25, -1-1j])
points = sc.as_complex([0j, 0.4+0.7j, -0.4-0.7j])
z = wp.empty_like(points)
valid = wp.empty(points.size, dtype=bool)
batch = sc.RectBatch([w], [(1, 3, 4, 6)], order=8)
mapping = batch.maps[0]
accel = sc.RectCauchy(mapping, order=12, initialize=False)

def pipeline():
    batch.solve(tol=1e-9, maxiter=180, block_dim=256, distributed=True)
    accel.refresh()
    wp.launch(polygon_to_rectangle, points.size, inputs=[accel.data, points],
              outputs=[z, valid])

pipeline()
# Optional host checks for this demo
print(batch.status.numpy(), accel.data.valid.numpy(), valid.numpy())
print(sc.to_numpy(z))
```

Use the solve flag, the table validity flag and the query flags. `refresh()` returns a one-element device array. A failed solve followed by refresh disables both accelerated calls, even after a successful previous solve. If preparation fails on a successfully solved map, call `rect_inverse` on the original map. Both accelerated calls reject exterior points and invalid tables with NaN and False. Exact vertices return their known prevertices. Use the direct path for other boundary points.

For a fixed map, run just the point kernel for later batches. After changing the polygon in place, solve again and refresh before using the table. To replay the whole pipeline on CUDA, warm up once, then capture `pipeline()` with `wp.ScopedCapture()`. Keep shapes and corner indices fixed. A [caller-defined solver kernel](strip_batch.md#solve-inside-a-caller-kernel) can use `tile_solve_strip` instead of the distributed solve. With an existing host `RectMap`, use `accel = sc.RectCauchy(m)` to build and check immediately.

## Accuracy and cost

- `RectBatch(order=8)` uses eight quadrature nodes per integration panel. The solve tolerance controls the disk side-ratio mismatch. Check `batch.diagnostics` for the achieved value. A tight tolerance can stall on a narrow waist. For the straight-sided benchmark the solver reached `1e-9` but stalled above `1e-11`.
- `RectCauchy(order=12)` uses twelve nodes per half-edge, independently of the solver order. The samples cluster more tightly at designated corners where the polygon angle is below 90 degrees. Preparing a map with M vertices and order q stores 2Mq boundary samples. Each thread sums these samples once, with constant temporary storage per query. The samples contain the rectangle point, its image and a complex boundary quadrature weight. Setup checks finite samples and rejects a side if its integrated weight differs from the edge vector by more than 1%. Passing this check does not certify the inverse error.
- For a point p, the Cauchy estimate divides the weighted sum of `z[j] / (w[j] - p)` by the corresponding sum of `1 / (w[j] - p)`. The common pole cancels near an edge. The contour follows the entire polygon, so two lobes can be separated by an exterior notch.
- The direct and refined Newton stopping threshold in polygon units is `max(0.01 * mapping.tol, 1e-14)`. For a batch, `mapping.tol` is `10**(-solve_order)`. With order eight, the threshold is `1e-10`. Check the returned flag even for an interior query.
- [Warp Tape](sensitivity.md#accelerated-inverse-queries) supports point gradients at regular interior points of a fixed map. The estimate differentiates the rational formula. The refined result uses the reciprocal forward derivative. Keep all solved and prepared data unchanged until the backward pass is complete.
