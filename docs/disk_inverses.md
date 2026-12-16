# Choosing a disk inverse

A disk map sends a point `z` in the unit disk to a point `w` in the target polygon. The inverse takes `w` and returns `z`. **Convexity refers to the polygon boundary.** An L-shaped polygon is nonconvex even if all your queries are in one arm.

- **Start with [direct inversion](#direct-inversion)** for a nonconvex polygon, a few queries or points close to the boundary.
- **Try the [series](#series-with-direct-retry)** for many interior queries on a bounded convex polygon, especially when the vertex count is large.
- **Try a [lookup table](#lookup-and-refinement)** when the same bounded convex map will serve many batches and you can afford to build a grid. Choose interpolation or use the grid to start Newton iteration.

The [tolerances](#what-the-tolerances-measure) use different units. In particular, the series checks a forward residual and the table reports a sampled inverse error.

Choose the [parameter solver](../README.md#many-polygons-and-many-queries) separately. Each method below can use `m.data` from a `DiskMap` or `batch.maps[i]` from a successful `DiskBatch` solve. Keep the original map and its arrays alive. Use the **same solved map** for acceleration, retries and comparisons. Different solvers can place the same polygon vertices at different positions on the unit circle.

Run each Python block as a separate script after [installing the package](../README.md#install).

## Direct inversion

The [C++ disk inverse](https://github.com/alecjacobson/sc-toolbox-cpp/blob/7313bef11b4e92f3f97c0e7f1629e531829a5539/cpp/src/dinvmap.cpp) supports ODE integration and Newton iteration. Warp uses Newton iteration with restarts for disk maps. Both support nonconvex polygons. Warp's `DiskMap.evalinv` calls the direct solver even if you also built an accelerator. The following example inverts one point in each arm of an L.

```python
import warp_sc as sc

polygon = sc.Polygon([0, 2, 2 + 1j, 1 + 1j, 1 + 2j, 2j])
m = sc.DiskMap(polygon)
z, ok = m.evalinv([0.25 + 1.25j, 1.5 + 0.5j], return_status=True)
if not ok.all():
    raise ArithmeticError("A direct inverse failed")
print(z)
```

In a kernel, use `z, ok = sc.inverse_map(mapping, w)` with `mapping: sc.MapData` and `w: wp.vec2d`. It returns `(NaN, False)` on failure. If you have a good initial disk coordinate, `z, ok = sc.inverse_from(mapping, w, z0)` tries just that seed. Discard the last iterate on `False`, even when finite. A convergence flag does not test polygon membership.

See [a caller kernel solving a square and an L](../examples/device.py) and [nonconvex tests near the boundary](stress.md). Crowding can prevent either the map solve or individual inversions from converging.

## Series with direct retry

`DiskSeries` approximates the **forward** map with a Taylor polynomial. `series_inverse` uses Newton iteration on that polynomial. Work per iteration scales with the polynomial degree, independently of the number of polygon vertices.

The current error check requires convexity to bound each normalized coefficient by one. For degree `D` and disk radius `r = |z| < 1`, the remaining tail is at most `r^(D+1) / (1-r)`. At degree 96 and tolerance `1e-10`, the tail test alone rules out `r ≥ 0.78`. Even a square can therefore have valid interior queries that need direct inversion. A higher degree can help at the cost of more work.

This example uses a square with one central point and one close to an edge. Each thread writes the final result, its success flag and whether the series supplied it. The solve and both query paths stay on device.

```python
import warp as wp
import warp_sc as sc

@wp.kernel(enable_backward=False)
def inverse_kernel(
    mapping: sc.MapData, solved: wp.array[bool],
    series: sc.DiskSeriesData, ready: wp.array[bool],
    points: wp.array[wp.vec2d], out: wp.array[wp.vec2d],
    valid: wp.array[bool], used_series: wp.array[bool],
):
    i = wp.tid()
    used_series[i] = False
    if not solved[0]:
        out[i] = wp.vec2d(wp.float64(wp.nan), wp.float64(wp.nan))
        valid[i] = False
        return
    if ready[0]:
        estimate, accepted = sc.series_inverse(series, points[i], wp.float64(1e-10))
        if accepted:
            out[i] = estimate
            valid[i] = True
            used_series[i] = True
            return
    z, ok = sc.inverse_map(mapping, points[i])
    out[i] = z
    valid[i] = ok

vertices = sc.as_complex([0, 1, 1 + 1j, 1j])
batch = sc.DiskBatch([vertices], order=12)
mapping = batch.maps[0]
series = sc.DiskSeries(mapping, degree=96, initialize=False)
points = sc.as_complex([0.5 + 0.5j, 0.5 + 0.01j])
out = wp.empty_like(points)
valid = wp.empty(points.size, dtype=bool)
used_series = wp.empty_like(valid)

solved = batch.solve(tol=1e-9, maxiter=100)
ready = series.refresh()
wp.launch(inverse_kernel, dim=points.size,
          inputs=[mapping, solved, series.data, ready, points],
          outputs=[out, valid, used_series])

print(valid.numpy(), used_series.numpy())  # [True, True] and [True, False]
```

Check flags in order.

1. `solved[0]` means the polygon solve succeeded. If it failed, skip every inverse for that map.
2. `ready[0]` means the prepared series is usable. With a valid map but no usable series, the example takes the direct path for every query.
3. `accepted` applies to just one point. A rejected series result is `(NaN, False)`. The caller explicitly retries that point and keeps the direct solver's flag in `valid[i]`.

For an already solved, fixed map, `sc.DiskSeries(m, degree=96)` prepares immediately, reads a device flag and raises `ValueError` for a nonconvex polygon. For [CUDA graph replay](../tests/test_series.py), allocate with `initialize=False` as above, warm up, then capture the solve, refresh and launch. Keep NumPy reads outside capture. Refresh after every change to the solved parameters. Reuse the prepared series if only the query points change.

## Lookup and refinement

`DiskInverseTable` samples the inverse on a grid covering the polygon's bounding box. Construction checks convexity, solves at interior grid nodes and reads a validation flag on the host. Build outside CUDA graph capture. A nonconvex polygon raises `ValueError`. Rebuild after changing the map.

Pass `table.data` to the kernel as `table: sc.DiskInverseData`.

- `z, error, accepted = sc.lookup_inverse(table, w, tolerance)` uses bicubic interpolation. A cell needs four valid interior corners. Boundary cells often fail this test. A rejection returns a NaN point and either a finite over-tolerance error or infinity for an unusable estimate.
- `z, ok = sc.refine_inverse(table, w)` uses any usable interpolant to seed Newton, even if a tighter lookup tolerance would reject it. It calls the direct inverse if the seed is unavailable or Newton fails. Call it on **every** point when you want a solver result throughout.

This example accepts interpolation for the first point. The second point lies in a cell touching the boundary, so the kernel calls `refine_inverse`.

```python
import warp as wp
import warp_sc as sc

@wp.kernel(enable_backward=False)
def lookup_kernel(
    table: sc.DiskInverseData, points: wp.array[wp.vec2d],
    out: wp.array[wp.vec2d], valid: wp.array[bool], interpolated: wp.array[bool],
):
    i = wp.tid()
    z, _error, accepted = sc.lookup_inverse(table, points[i], wp.float64(1e-3))
    interpolated[i] = accepted
    if accepted:
        out[i] = z
        valid[i] = True
    else:
        refined, ok = sc.refine_inverse(table, points[i])
        out[i] = refined
        valid[i] = ok

m = sc.DiskMap(sc.Polygon([0, 1, 1 + 1j, 1j]), tol=1e-12)
table = sc.DiskInverseTable(m, resolution=8)
points = sc.as_complex([0.444 + 0.388j, 0.03 + 0.02j])
out = wp.empty_like(points)
valid = wp.empty(points.size, dtype=bool)
interpolated = wp.empty_like(valid)
wp.launch(lookup_kernel, dim=points.size, inputs=[table.data, points],
          outputs=[out, valid, interpolated])
print(valid.numpy(), interpolated.numpy())  # [True, True] and [True, False]
```

## What the tolerances measure

| Setting | Quantity checked |
|---|---|
| `DiskBatch.solve(tol=...)` | Maximum relative mismatch of normalized polygon side lengths during the parameter solve |
| `inverse_map` and `refine_inverse` | Direct solver convergence using the map's precision. Neither takes a per-query tolerance |
| `series_inverse(..., tol)` | Forward polynomial residual in units of `abs(f′(0))` plus the truncation bound |
| `lookup_inverse(..., tolerance)` | Largest distance in disk coordinates between interpolation and Newton refinement at the cell center and four edge midpoints |

For `DiskBatch`, the quadrature `order` sets the map precision used by direct Newton iteration. Changing `batch.solve(tol=...)` changes the stopping test for the side lengths. The series test excludes floating-point error, parameter solve error and quadrature error in `f(0)`. It does not bound the distance to the true preimage. The table reports a sample, so the error at an individual query can exceed the reported value.

The [10-million-point benchmark](../benchmarks/README.md#large-disk-problems) measures series queries on a smooth convex polygon with no direct retries. For your workload, measure setup, the fraction of rejected queries and the time to finish them.

See [precision choices](precision.md) for FP32 point arrays and native FP32 solves. For [point gradients](sensitivity.md#accelerated-inverse-queries), keep the FP64 map and any accelerator fixed during forward and backward passes.
