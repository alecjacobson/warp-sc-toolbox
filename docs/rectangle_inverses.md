# From a nonconvex polygon to a rectangle

Choose a rectangle map when four boundary vertices should become the four corners. In the toolbox convention, the **forward** map goes from the rectangle to the polygon. The **inverse** takes each polygon point into the rectangle. A strip or half-plane map gives a different output domain.

Use a simple counterclockwise boundary with a positive-width waist. An hourglass is fine. A self-intersecting bow tie or a boundary pinched to a single point falls outside this contract. Supply four distinct **one-based** corner indices in counterclockwise order, starting with a long side. The corners go to `(K, 0)`, `(K, Kp)`, `(-K, Kp)`, `(-K, 0)`. Read `(L, K, Kp)` from `mapping.periods[0]`. If you need coordinates in the unit square, use `((x + K)/(2*K), y/Kp)`. Rescaling the two axes separately generally changes angles.

For example, sample each of two opposing curves at 50 points including both endpoints, then connect corresponding ends with straight segments. Traverse the lower curve left to right, then the upper curve right to left. This gives 100 vertices and corners `(1, 50, 51, 100)`. Each straight end is already represented exactly by its endpoints. Start with `distributed=True` for a single map of this size.

## Choose the inverse

All four methods are FP64 Warp functions for bounded convex **and concave** targets. Each returns a rectangle point and a Boolean. The edge method also returns the inverse Jacobian determinant. The convexity restriction on the disk series and disk lookup table is specific to those disk accelerators.

| Use case | Call in your kernel | Meaning of success |
|---|---|---|
| A few points, or points on edges | `sc.rect_inverse(mapping, p)` | Direct Newton solve converged or hit a known vertex |
| Many points strictly between vertices on polygon edges | `sc.rect_boundary_inverse(table, p)` | Located an edge and inverted its arclength approximation with a finite positive determinant |
| Large batches of interior points, with accuracy tested on your geometry | `sc.rect_cauchy_inverse(table, p)` | Finite estimate inside the rectangle, **no per-point error bound** |
| Require a forward residual check on each interior point | `sc.rect_cauchy_refined(table, p)` | Newton converged from the estimate or a direct restart, or hit a known vertex |

For interior points on a new polygon, start with refinement. To decide if the faster estimate is accurate enough, measure `wp.length(sc.rect_map(mapping, z) - p)` on representative queries, including points near corners and along the waist. Compare rectangle coordinates directly if those are your error metric. A small residual in polygon coordinates can correspond to a larger error in the rectangle near a prevertex. Increasing the boundary quadrature order can help. Validate each new configuration.

The direct inverse starts Newton iteration with a local estimate near the closest polygon vertex. If that estimate is unusable or iteration stalls, it tries the rectangle center and then points near the prevertices. See the [interior strip comparison](../benchmarks/rectangle/interior.md) for timings and accuracy near the ends of long channels.

## Boundary points and inverse area scale

Use `RectBoundary` when the query points lie on the original polygon edges. For example, [a strip between two polylines](../benchmarks/rectangle/polyline.md) has two long sides and a straight segment at each end. The [channel solve](strip_batch.md#long-channels) handles this geometry directly. The table also accepts a solved `RectMap` or a rectangle from `batch.solve()`.

```python
import warp as wp
import warp_sc as sc

@wp.kernel(enable_backward=False)
def edge_kernel(table: sc.RectBoundaryData, p: wp.array[wp.vec2d],
                z: wp.array[wp.vec2d], det: wp.array[wp.float64],
                valid: wp.array[bool]):
    i = wp.tid()
    point, area, ok = sc.rect_boundary_inverse(table, p[i])
    z[i] = point
    det[i] = area
    valid[i] = ok

w = sc.as_complex([0, 16, 16+1j, 1j])
p = sc.as_complex([0.5, 8+1j])
z = wp.empty_like(p)
det = wp.empty(p.size, dtype=wp.float64)
valid = wp.empty(p.size, dtype=bool)
batch = sc.RectBatch([w], [(1, 2, 3, 4)], order=8)
table = sc.RectBoundary(batch.maps[0], initialize=False)

def pipeline():
    batch.solve_channel(tol=1e-10)
    table.refresh()
    wp.launch(edge_kernel, p.size, [table.data, p, z, det, valid])

pipeline()
print(batch.status.numpy(), table.data.valid.numpy(), valid.numpy())
print(sc.to_numpy(z), det.numpy())
```

Check all three status arrays. Reuse the table for later queries on the same map. After a change to the vertex buffer, repeat the solve and `refresh()`. After warmup, the whole pipeline can run in a CUDA graph. The [batched example](../benchmarks/polyline.py) passes an array of tables to a single query kernel.

- **Meaning of det J.** For the forward map `w = f(z)`, the inverse determinant is the limit of `1 / |f'(z)|²` from inside the polygon. It applies to the native rectangle. Divide by `2*K*Kp` if you rescale the rectangle to the unit square. A point shared by neighboring polygons has a separate value in each map.
- **Accepted points.** Each thread searches the edges by projection. The perpendicular tolerance is 32 FP64 epsilons times the largest of the edge length and endpoint norms, capped at `1e-11` times the edge length. Vertices, off-edge points, invalid tables and failed iterations return NaNs and `False`. For exact vertices use `rect_inverse` for coordinates alone. The derivative can be singular there.
- **Accuracy.** The table removes endpoint powers and approximates forward speed and arclength on each half-edge with Chebyshev series. The default order is 32. Setup checks high coefficients, positive sampled speeds and agreement with physical edge lengths to `1e-7` relative. Increase the order if preparation fails on a well-resolved map. These checks do not bound every query error. Check `rect_map(mapping, z)` against the input and compare det J to `wp.float64(1) / wp.length_sq(sc.rect_derivative(mapping, z))` away from vertices. This accelerator is forward only.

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

Use the solve flag, the table validity flag and the query flags. `refresh()` returns a one-element device array. A failed solve followed by refresh disables both Cauchy calls, even after a successful previous solve. If preparation fails on a successfully solved map, call `rect_inverse` on the original map. Both Cauchy calls reject exterior points and invalid tables with NaN and False. Exact vertices return their known prevertices. Use the direct or edge method for other boundary points.

For a fixed map, run just the point kernel for later batches. After changing the polygon in place, solve again and refresh before using the table. To replay the whole pipeline on CUDA, warm up once, then capture `pipeline()` with `wp.ScopedCapture()`. Keep shapes and corner indices fixed. A [caller-defined solver kernel](strip_batch.md#solve-inside-a-caller-kernel) can use `tile_solve_strip` instead of the distributed solve. With an existing host `RectMap`, use `accel = sc.RectCauchy(m)` to build and check immediately.

## Accuracy and cost

- `RectBatch(order=8)` uses eight quadrature nodes per integration panel. The solve tolerance controls the disk side-ratio mismatch. Check `batch.diagnostics` for the achieved value. A tight tolerance can stall on a narrow waist. For the straight-sided benchmark the solver reached `1e-9` but stalled above `1e-11`.
- `RectCauchy(order=12)` uses twelve nodes per half-edge, independently of the solver order. The samples cluster more tightly at designated corners where the polygon angle is below 90 degrees. Preparing a map with M vertices and order q stores 2Mq boundary samples. Each thread sums these samples once, with constant temporary storage per query. The samples contain the rectangle point, its image and a complex boundary quadrature weight. Setup checks finite samples and rejects a side if its integrated weight differs from the edge vector by more than 1%. Passing this check does not certify the inverse error.
- For a point p, the Cauchy estimate divides the weighted sum of `z[j] / (w[j] - p)` by the corresponding sum of `1 / (w[j] - p)`. The common pole cancels near an edge. The contour follows the entire polygon, so two lobes can be separated by an exterior notch.
- The direct and refined Newton stopping threshold in polygon units is `max(0.01 * mapping.tol, 1e-14)`. For a batch, `mapping.tol` is `10**(-solve_order)`. With order eight, the threshold is `1e-10`. Check the returned flag even for an interior query.
- [Warp Tape](sensitivity.md#accelerated-inverse-queries) supports point gradients at regular interior points of a fixed map. The estimate differentiates the rational formula. The refined result uses the reciprocal forward derivative. Keep all solved and prepared data unchanged until the backward pass is complete.
