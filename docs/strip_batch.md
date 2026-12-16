# Batched strip and rectangle maps

`StripBatch` and `RectBatch` solve maps in FP64 for simple, bounded counterclockwise polygons. Supply one flat Warp `vec2d` array per polygon, without a repeated closing vertex. Use two distinct **one-based** end indices per strip and four distinct **one-based** corners in cyclic order per rectangle. A batch can contain polygons with different numbers of vertices.

## Solve and query on device

```python
import warp as wp
import warp_sc as sc
from warp_sc import RectBatch, StripBatch, StripWork, tile_solve_strip

vertices = [sc.as_complex([4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j]),
            sc.as_complex([0, 1, 1 + 1j, 1j])]
strips = StripBatch(vertices, ends=[(1, 4), (1, 3)])
rectangles = RectBatch(vertices, corners=[(1, 2, 3, 4), (1, 2, 3, 4)])

@wp.kernel(enable_backward=False)
def inverse_kernel(work: wp.array[StripWork], solved: wp.array[bool],
                   w: wp.array2d[wp.vec2d], z: wp.array2d[wp.vec2d],
                   valid: wp.array2d[bool]):
    b, i = wp.tid()
    valid[b, i] = False
    if solved[b]:
        m = work[b].data
        if m.rectangle:
            point, ok = sc.rect_inverse(m, w[b, i])
        else:
            point, ok = sc.strip_inverse(m, w[b, i])
        z[b, i] = point
        valid[b, i] = ok

w = sc.as_complex([0.25j, 0.2 + 0.4j]).reshape((2, 1))
z = wp.empty_like(w)
valid = wp.empty(w.shape, dtype=bool)

def run(batch):
    solved = batch.solve(tol=1e-10, maxiter=180, distributed=True)
    wp.launch(inverse_kernel, w.shape, inputs=[batch.work, solved, w, z, valid])

run(strips)
print(valid.numpy(), sc.to_numpy(z))
run(rectangles)
print(valid.numpy(), sc.to_numpy(z))
```

Check the solve flag before querying each map, then check the inverse flag for each point. The example leaves the output untouched for failed solves. `batch.maps[b]` and `work[b].data` expose the same `StripData`. Use it with `strip_map`, `strip_derivative` and `strip_inverse`, or their `rect_*` equivalents.

For many polygon-to-rectangle queries on a fixed map, [prepare a boundary integral](rectangle_inverses.md) with `RectCauchy(batch.maps[b])`. Both approximate and Newton-refined inverses support simple nonconvex polygons. For graph capture, allocate with `initialize=False` and call `refresh()` inside the graph after the solve.

## Solve inside a caller kernel

```python
@wp.kernel(enable_backward=False)
def solve_kernel(work: wp.array[StripWork], status: wp.array[bool]):
    b, lane = wp.tid()
    ok = tile_solve_strip(work[b], lane, wp.float64(1e-10), 180)
    if lane == 0:
        status[b] = ok

wp.launch_tiled(solve_kernel, dim=len(vertices), block_dim=128,
                inputs=[strips.work, strips.status])
```

Every lane in a tile must participate. All lanes receive the same flag and may query a successful result immediately. The default `batch.solve()` uses this one-block-per-polygon schedule. Set `distributed=True` to spread disk quadrature across blocks for larger polygons.

Both schedules support CUDA graph replay. Allocate buffers first and warm up the kernels. Capture `run(batch)` in `wp.ScopedCapture()` and launch the graph with `wp.capture_launch(capture.graph)`. Change the **original vertex arrays** and point arrays in place between replays. Keep the batch and all arrays alive. The normalized `batch.maps[b].w` is output storage. Recreate the batch if sizes or labels change.

## Long channels

When two long polylines meet at straight end caps, call `batch.solve_channel(tol=1e-9, maxiter=60)` on a `RectBatch`. Each cap must be a single edge, from corner 2 to 3 and from corner 4 to 1. For example, traverse 51 samples along the lower side and 51 back along the upper side, with corner indices `(1, 51, 52, 102)`. The two sides may also have different sample counts. Use `batch.solve()` for subdivided caps.

Long channels can crowd the intermediate disk prevertices. This solver works directly in a unit-height strip. It adjusts gaps along both chains, uses the two ends to set the complex scale and checks the largest relative mismatch of all edge vectors against `tol`. CUDA blocks cooperate on half-edge quadrature. The fixed launch schedule skips converged maps on device and supports graph capture. It is a multi-kernel operation. The one-block `tile_solve_strip` uses the disk method.

Check `batch.status` and `batch.diagnostics` as for other solves. Iteration can stall, and extreme aspect ratios can exceed the FP64 range of the elliptic conversion (code 4). For queries on the polylines themselves, see [boundary inverses and area scale](rectangle_inverses.md#boundary-points-and-inverse-area-scale).

## Normalization and convergence

`batch.solve()` computes disk prevertices, then changes coordinates using boundary chord ratios. For a strip, the two ends map to negative and positive infinity. The first finite lower prevertex fixes the horizontal origin. Short sides may require a swap of ends or inserted midpoints, following the direct strip constructor. For a rectangle, the four-corner cross ratio determines the strip length and elliptic periods. The first requested corner stays fixed at the lower right. Choose nonflat corners and avoid a flat vertex immediately before the first corner when comparing to the direct constructor, which may rotate its normalization in that case.

For a long, thin rectangle, the intermediate disk coordinates can drift toward one end and lose precision at the other. Both `RectBatch` schedules remove the first sine and cosine modes from the disk spacing update to limit this drift. Convergence still requires the original side ratios to meet the tolerance. The transformation to strip coordinates uses Ptolemy's identity to preserve small differences near the far end.

Read strip prevertices from `data.z`, rectangle prevertices from `data.rect_z` and the rectangle's `(L, K, Kp)` from `data.periods[0]`. The rectangle spans `[-K, K] × [0, Kp]`. A noncorner vertex at the midpoint of a horizontal rectangle side corresponds to a strip infinity. Internal strip coordinates and multiplier magnitudes can depend strongly on rounding there. Compare the rectangle prevertices and mapped values in that case.

The stopping tolerance controls relative side-ratio error in the disk solve or relative edge mismatch in the channel solve. It does not bound query error. `batch.diagnostics` records the termination code, iteration count, last error and minimum finite boundary gap in the output domain. On failure, the multiplier and periods are NaN.

Near a rectangle corner, two well-separated rectangle prevertices can map to nearly identical strip coordinates. Very close to a corner, rectangle evaluation uses coordinates relative to that corner to preserve small displacements. The parameter solver still checks the separation of adjacent strip prevertices. The solver reports code 3 if an adjacent pair is within twice the vertex tolerance (`10**(-order)`) in either coordinate system. The reported `min_gap` remains in rectangle coordinates. Increasing the quadrature order reduces the vertex tolerance.

| Code | Meaning |
|---|---|
| 0 | Converged |
| 1 | Invalid input or failed initialization |
| 2 | Parameter iteration failed to converge |
| 3 | Crowded or misordered transformed prevertices |
| 4 | Nonfinite transform or unusable multiplier |

Highly elongated polygons can fail through crowding or nonconvergence. Self-intersections are not exhaustively checked. Use the direct constructors for polygons with vertices at infinity and explicit angle data. The cooperative solver is forward only.
