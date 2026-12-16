# Choosing precision for disk maps

The default `DiskBatch` solver uses FP64. Use it for tight tolerances,
crowded vertices or many small turns. For FP32 point arrays with a
double-precision map, use `forward_map_mixed` and `inverse_map_mixed`.
They retain FP64 geometry, quadrature weights, accumulation and Newton
updates while evaluating the factor logarithms and angles in FP32.
In a kernel, `z, ok = sc.inverse_map_mixed(mapping, w)` takes an FP64
`MapData` and a `wp.vec2f` point. It returns a `wp.vec2f` and a convergence
flag. This direct path supports nonconvex polygons and has no Tape contract.
For FP64 points see [choosing a disk inverse](disk_inverses.md).

`DiskBatch32` is an opt-in **native FP32 parameter solve** for well-resolved
polygons. It stores the vertices, gaps, exponents and complex multiplier in
single precision. All real arithmetic in `tile_solve_disk32` uses FP32,
including the reductions and integration. A block solves one instance with
O(N) storage and O(N²) arithmetic per iteration. There is no distributed
variant or Tape contract for this solver.

## Solve and inspect a polygon

~~~python
import warp as wp
from warp_sc.batch import DiskBatch
from warp_sc.batch32 import DiskBatch32, DiskStatus32, DiskWork32, tile_solve_disk32

w = wp.array([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], dtype=wp.vec2f)
batch = DiskBatch32([w])
codes = batch.solve(tol=5e-5, maxiter=100)
info = batch.diagnostics[0]
print(DiskStatus32(int(codes.numpy()[0])).name, info.error.numpy()[0])
~~~

Supply bounded, simple counterclockwise polygons without a repeated
closing point. Center and scale the coordinates **before** rounding them
to FP32. A translation far from the origin may erase short edges or make
the corner angles unreliable. The winding check assumes a simple polygon.

Each result is an integer code. **Success is `DiskStatus32.OK == 0`**.
Check this explicitly in device code. Failure leaves a NaN multiplier
and invalidates the map. Only the diagnostic arrays remain meaningful.
The last prevertex is 1. As in `DiskBatch`, the other two normalization
parameters depend on the initial side lengths.

| Code | Meaning |
|---|---|
| `OK` | Both the normalized side residual and quadrature check passed. |
| `TOLERANCE` | The request is below the supported floor of 64 FP32 epsilons, about 7.63e-6. |
| `INVALID_POLYGON` | Nonfinite geometry or incorrect winding. |
| `UNRESOLVED_EDGE` | An edge is repeated, too short relative to coordinate precision or shorter than 2⁻⁶³. |
| `ANGLE_NOISE` | A corner is too close to flat or folded, or angular uncertainty exceeds the requested tolerance. |
| `UNRESOLVED_GAP` | An angular gap collapsed or fell to 64 FP32 epsilons or less in radians. |
| `QUADRATURE` | Nonfinite arithmetic or failure of the extra integration check. |
| `ITERATION_LIMIT` | The gap iteration exhausted its budget. |

`info.iterations[0]` counts side-length iterations. `info.min_gap[0]` is
the smallest estimated prevertex spacing in radians. `info.angle_noise[0]`
is the maximum estimated turn uncertainty in units of π. For an edge
from a to b, the solver estimates its direction uncertainty in radians
as ε (|a| + |b|) / |b − a|. Add both adjacent estimates and divide by π
for each vertex. Turns within four such uncertainties of zero or ±1 are
rejected. This first-order screening estimate cannot recover information
already lost in the input.

The absolute edge floor of 2⁻⁶³ (about 1.08e-19) keeps squared lengths
in the normal FP32 range. For tiny polygons, underflow can bias every
side by the same factor. In that case, the length ratios can agree even
as the map multiplier loses accuracy. Scale such polygons before solving.

## Call from a tiled kernel

~~~python
@wp.kernel(enable_backward=False)
def solve_kernel(work: wp.array[DiskWork32], codes: wp.array[int]):
    instance, lane = wp.tid()
    code = tile_solve_disk32(work[instance], lane, 5e-5, 100)
    if lane == 0:
        codes[instance] = code

wp.launch_tiled(solve_kernel, dim=len(batch.maps),
                inputs=[batch.work, batch.status], block_dim=128, device=w.device)
~~~

All lanes must participate. `work[instance].data` holds the FP32 arrays
`w`, `z`, `beta` and `c`. To use the standard query functions, prepare a
`DiskBatch` destination and promote the successful maps on the device.
Use a separate writable memory span for each destination polygon. These
spans must be disjoint from every input vertex array. Each destination
stride must accommodate a full 16-byte `vec2d` without overlap. Multiple
solves can share the same read-only input vertices.

~~~python
queries = DiskBatch([wp.empty(m.w.size, dtype=wp.vec2d, device=w.device)
                     for m in batch.maps], order=12)
ready = batch.promote(queries)
~~~

Gate queries on the device boolean `ready[i]`. Use `queries.maps[i]` as the
`MapData` argument. Promotion overwrites the destination vertices, normalizes
the prevertices onto the unit circle and builds fresh FP64 Gauss–Jacobi
rules. It preserves the FP32 solve accuracy. In particular, the forward
map can have small discontinuities where its nearest integration anchor
changes. Even a square's center can fail the tighter FP64 inverse residual
check. Inspect each inverse's success flag and use a full FP64 solve when
necessary. Promotion does not validate a [series](disk_inverses.md#series-with-direct-retry).
Its stricter FP64 checks on the turning exponents can still fail. Check
the result of `series.refresh()` separately.

Allocate and warm up before graph capture. Capture the solve, promotion and
queries together. Update the original `w` arrays in place before replay and
keep both batches alive. The NumPy reads above are for inspection outside
capture. See the [graph replay test](../tests/test_batch32.py).

## Accuracy evaluation

The solver adjusts positive angular gaps to match normalized edge lengths.
For each half-arc of signed width A, it substitutes s = A tᵖ with
p = 2 / (1 + β) to cancel the corner singularity. An eight-point
Gauss–Legendre rule integrates the smooth factors. Upon convergence it
repeats the integration with two panels per half-arc using the same
rounded prevertices. `info.quadrature_error[0]` measures the largest
relative change in edge integral. `info.error[0]` measures the largest
absolute difference from 1 of the normalized target-to-mapped side ratios.
Both must meet the requested tolerance. This checks consistency and
does not bound errors of individual inverse queries.

The table shows the largest relative **complex edge displacement error**
measured independently after promotion. Each edge was integrated through
the disk center using FP64 order-12 quadrature. The native solve used
`tol=5e-5`, 100 iterations at most and 128 CUDA threads per block in Warp
1.20.1 on x86-64 and an RTX PRO 6000 Blackwell MIG slice.

| Polygon | CPU | CUDA |
|---|---:|---:|
| Unit square | 1.58e-7 | 1.18e-7 |
| Six-vertex elbow above | 4.49e-5 | 4.48e-5 |
| 3 by 1 rectangle | 4.77e-5 | 4.78e-5 |
| Smooth 257-gon | 4.57e-5 | 4.57e-5 |
| Smooth 1,024-gon | 3.69e-5 | 4.91e-5 |

The smooth family uses w = t + 0.03 t³ at consecutive Nth roots of unity
starting at 1. Both devices rejected the 10,000-gon before iteration with
an estimated turn uncertainty of 2.58e-4. Both rejected a 5 by 1 rectangle
on the second quadrature pass and a 10 by 1 rectangle on the gap test.
For these cases, retain the original FP64 vertices and use `DiskBatch`.

## Solve time on CUDA

For one smooth polygon, the fastest schedule changed with size. These are
medians in milliseconds of three synchronized warm solves with preallocated
arrays, `tol=5e-5`, `maxiter=100` and 128 lanes per tile. The FP64 runs
used order 8. Every solve passed its own acceptance checks. The two
precisions use different integration rules and convergence checks, so
the table compares the available solvers rather than arithmetic throughput.

| Vertices | FP32 tile | FP64 tile | FP64 distributed |
|---:|---:|---:|---:|
| 32 | 0.885 | 2.282 | 2.129 |
| 128 | 2.589 | 11.920 | 2.080 |
| 256 | 9.724 | 29.720 | 2.036 |
| 1,000 | 145.574 | 259.447 | 7.169 |

The [solve benchmark](../benchmarks/solves/README.md) describes the same
MIG hardware. The cooperative exclusive lock was held and monitoring found
no other activity. MIG limited visibility. The four-core cgroup recorded
no additional throttling during this run.

Run this in a CUDA environment after importing the package.

```python
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp
import warp_sc as sc

with wp.ScopedDevice("cuda:0"):
    for n in (32, 128, 256, 1000):
        t = np.exp(2j * np.pi * np.arange(n) / n)
        w = t + 0.03 * t**3
        xy = w.astype(np.complex64).view(np.float32).reshape(-1, 2)
        single = sc.DiskBatch32([wp.array(xy, dtype=wp.vec2f)])
        double = sc.DiskBatch([sc.as_complex(w)], order=8)
        for batch, options in ((single, {}), (double, {}), (double, {"distributed": True})):
            times = []
            for _ in range(4):
                start = perf_counter()
                status = batch.solve(5e-5, 100, 128, **options)
                wp.synchronize_device()
                times.append(1000 * (perf_counter() - start))
                expected = sc.DiskStatus32.OK if batch is single else True
                np.testing.assert_array_equal(status.numpy(), expected)
            print(n, type(batch).__name__, options, median(times[1:]))
```
