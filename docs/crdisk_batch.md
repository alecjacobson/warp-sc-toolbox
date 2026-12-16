# Cross-ratio disk batches

`CrDiskBatch` solves bounded, simple counterclockwise polygons with at least four finite vertices. Each internal diagonal supplies a disk chart. The batch rebuilds its triangulation and quadrature from the input vertices on every solve. The device functions `crmap`, `crderiv` and `crinvmap` take the resulting `CrDiskData`.

```python
import warp as wp
import warp_sc as sc

vertices = sc.as_complex([1j, -1 + 1j, -1 - 1j, 1 - 1j, 1, 0])
batch = sc.CrDiskBatch([vertices], order=12, split_sizes=[6])
ok = batch.solve(tol=1e-10)
print(ok.numpy(), batch.workspace[0].error.numpy())
```

The optional `split_sizes` argument gives the vertex count **after** inserting two points per sharp corner. Omit it to compute and read those counts once during allocation. Providing counts permits allocation before the inputs have been populated. A count mismatch fails the affected solve, so rebuild the workspace if a deformation changes the count. Warm up before CUDA graph capture and update the input arrays in place.

## Solve inside a kernel

```python
@wp.kernel(enable_backward=False)
def centers(works: wp.array[sc.CrDiskWork], out: wp.array[wp.vec2d], ok: wp.array[bool]):
    b, lane = wp.tid()
    state = works[b]
    success = sc.tile_solve_crdisk(state, lane, wp.float64(1e-10), 100)
    if lane == 0:
        ok[b] = success
        if success:
            out[b] = sc.crmap(state.parameters.data, wp.vec2d())

out = wp.empty(1, dtype=wp.vec2d)
wp.launch_tiled(centers, dim=1, inputs=[batch.work, out, batch.status], block_dim=128)
```

All lanes must participate. Each block processes one polygon. One lane builds the chart graph and normalizes the final map. The block shares Jacobi rule generation, chart embedding, corner integration and the log cross-ratio iteration. The solver corrects each log parameter by the difference of log magnitudes of the current and target cross ratios. This iteration can fail even where the direct Broyden solver succeeds. Storage is quadratic in the split vertex count.

## Diagnostics

Read the success flag before any point queries. For additional information, `batch.workspace[b]` exposes device arrays for the integer `status` (see `CrDiskStatus`), `iterations` and maximum absolute log-ratio residual `error`. The residual is dimensionless. The complex cross-ratio discrepancies are stored in `parameters.error` after successful convergence. The prevertex cross ratios are `exp(x)`.

Failed solves invalidate the affine multipliers. The solver distinguishes invalid polygons, changed split counts, failed triangulation, unsupported narrow channels, nonfinite arithmetic, exhausted iterations and failed chart normalization. Neither solver implements the toolbox's additional narrow-channel retriangulation.
