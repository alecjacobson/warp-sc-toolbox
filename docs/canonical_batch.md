# Batched half-plane and exterior maps

Use `HplBatch` to map the upper half-plane to the inside of a bounded simple polygon. Use `ExterBatch` to map the punctured unit disk to its exterior. Both solve in FP64 and expose the same `MapData` accepted by `forward_map`, `derivative` and `inverse_map`.

## Solve once and query many points

```python
import warp as wp
import warp_sc as sc

@wp.kernel(enable_backward=False)
def evaluate(
    works: wp.array[sc.CanonicalWork],
    solved: wp.array[bool],
    points: wp.array2d[wp.vec2d],
    preimages: wp.array2d[wp.vec2d],
    valid: wp.array2d[bool],
):
    b, i = wp.tid()
    valid[b, i] = False
    if solved[b]:
        z, ok = sc.inverse_map(works[b].data, points[b, i])
        preimages[b, i] = z
        valid[b, i] = ok

vertices = [sc.as_complex([0, 1, 1 + 1j, 1j]), sc.as_complex([0, 1, 1j])]
batch = sc.HplBatch(vertices, order=12)
points = sc.as_complex([0.5 + 0.5j, 0.2 + 0.3j]).reshape((2, 1))
preimages = wp.empty_like(points)
valid = wp.empty(points.shape, dtype=bool)

def run():
    solved = batch.solve(tol=1e-9, maxiter=128, distributed=True)
    wp.launch(evaluate, points.shape, inputs=[batch.work, solved, points, preimages, valid])

run()
print(valid.numpy(), sc.to_numpy(preimages))
```

Pass one flat counterclockwise `wp.vec2d` array per polygon. Use at least three finite vertices, omit a duplicate closing vertex, and keep the batch alive while kernels or graphs use its arrays. The solver checks side lengths and winding. Inputs must be simple polygons. Self-intersections are not exhaustively checked.

The default schedule assigns one thread block to each polygon. For larger polygons, `distributed=True` spreads quadrature across the grid and issues a fixed number of iterations. Converged and failed instances stop doing numerical work. Both schedules are capturable after warmup. On CUDA, capture `run()` with `wp.ScopedCapture()`, update the original vertex and query arrays in place, and replay with `wp.capture_launch(capture.graph)`. Keep host reads outside capture.

## Solve in a caller kernel

```python
@wp.kernel(enable_backward=False)
def solve_kernel(works: wp.array[sc.CanonicalWork], status: wp.array[bool]):
    b, lane = wp.tid()
    ok = sc.tile_solve_canonical(works[b], lane, wp.float64(1e-9), 128)
    if lane == 0:
        status[b] = ok

wp.launch_tiled(solve_kernel, dim=len(vertices), inputs=[batch.work, batch.status], block_dim=128)
```

Every lane must enter the function. On return, all lanes receive the same flag and may query `works[b].data` immediately on success. For millions of queries, a separate launch gives each point its own thread.

## Normalization and diagnostics

The half-plane solver transforms the disk solution with a Cayley map. The first, penultimate and last vertices correspond to −1, +1 and infinity respectively. The exterior solver reverses the input order, so its final prevertex 1 maps to the original first vertex. It uses the unit magnitude of the double pole on the circle to reuse disk arc quadrature. Half steps in log-gap coordinates damp the side-length iteration. The solver checks the residue at zero independently to enforce closure.

The batches keep the specified anchor vertices even when a collinear side gives a flat angle. The direct constructors may rotate such polygons during preprocessing. Inputs with an infinite vertex, slits or repeated neighbors are outside the batch contract.

Check the device status array before querying. Each failed solve invalidates the complex multiplier. The optional `batch.diagnostics.numpy()` readback includes one record per polygon.

| Field | Meaning |
|---|---|
| `code` | 0 on success, 1 for invalid input or initialization, 2 for a failed disk solve or exhausted iteration limit, 3 for unresolved prevertex gaps, 4 for a numerical failure during normalization or quadrature |
| `iterations` | Number of side updates completed |
| `error` | Maximum discrepancy of normalized target-to-integrated side length ratios from 1 |
| `min_gap` | Smallest finite half-plane spacing or exterior prevertex chord, or 0 if unavailable |
| `closure` | Absolute exterior integral around zero divided by the integrated perimeter, NaN for the half-plane |

Both the side discrepancy and, for exterior maps, closure must meet `tol`. These criteria do not bound absolute error in a query. Pairs within twice the forward evaluator's vertex snap tolerance are rejected. A higher quadrature order reduces the snap tolerance, which is `10**(-order)`. Severe crowding may still exceed FP64 resolution.
