# Interior inverses on five long strips

Each implementation solved the same five rectangle maps and inverted **100,000 strictly interior points**. All three returned finite rectangle coordinates for every point. The table gives median FP64 wall times for the whole workload.

| Implementation | Construct and solve 5 maps | Invert 100,000 interior points |
|---|---:|---:|
| Original C++ on CPU | 3,707.83 ms | 31,399.15 ms |
| Warp on CPU | 457.57 ms | 10,103.32 ms |
| Warp on GPU | 10.75 ms | 348.90 ms |

On the same CPU, Warp was **8.1× faster for the solve** and **3.1× faster for inversion**. Running the same Warp code on CUDA gave a further **42.5×** and **29.0×**, respectively. These ratios describe this geometry, point distribution and hardware. The two libraries use different numerical algorithms.

## Query distribution

Six ordered polylines define five strips. Each polygon has 102 vertices, with 51 samples along the lower side from left to right and 51 back along the upper side. The one-based corners are `(1, 51, 52, 102)`. All coordinates retain the original scale in µm.

The [sampler](../polyline_input.py) draws 20,000 points uniformly by area in each strip using NumPy seed 47. It draws an x coordinate uniformly along the strip and a height uniformly between zero and the strip's maximum thickness. At that x, it adds the height to the interpolated lower side and keeps the point only if it is strictly inside the strip. Wider portions receive proportionally more samples. An independent winding-number check confirmed all 100,000 locations were interior. The minimum distance to any edge of the corresponding polygon was `2.97e-6` µm.

## Algorithms and accuracy

- **C++** used the original [sc-toolbox-cpp](https://github.com/alecjacobson/sc-toolbox-cpp) 0.1.0 Python bindings. We constructed five `Polygon` and `RectMap` objects at tolerance `1e-8` and called the vectorized `evalinv` once per map. The inverse uses ODE integration and Newton iteration.
- **Warp** used `RectBatch(order=8)` and [`solve_channel(tol=1e-10, maxiter=60)`](../../docs/strip_batch.md#long-channels). The five solves converged in 21, 11, 28, 11 and 21 iterations. Both backends ran the same two-dimensional kernel calling the general `rect_inverse` function once per point. The query time covers inverse coordinates alone.
- **Verification** used each implementation's own forward map to return every result to polygon coordinates. The maximum round-trip distance was `6.79e-12` µm for C++ and at most `1.00e-10` µm for both Warp runs. Both Warp backends agreed with C++ to within `2.91e-7` in the native rectangle coordinates. The benchmark checks that the vertices, corners and query arrays exactly match the saved C++ inputs before comparing answers.

The [previous Warp inverse](https://github.com/alecjacobson/warp-sc-toolbox/blob/e46f9be97a121b633313198f42b2158dd61c190a/warp_sc/strip.py#L346-L387) failed to converge for 99 points in the center strip on both backends. Moving every starting point toward the rectangle center left some points near the ends without a nearby initial guess. The [updated inverse](../../warp_sc/strip.py) estimates the local scale and rotation from the two neighbors of the closest polygon vertex, then starts Newton iteration there. The original restarts and residual threshold remain in place. All timings in the table use the corrected Warp implementation.

## Timing conditions

The [benchmark](../interior.py) warmed up each implementation with a solve and 32 inversions per map. Each column is the median of three separately timed trials. Solve time includes fresh map construction and workspace allocation. The query trials reuse the final solved maps. C++ processes the maps serially. Warp batches them and synchronizes the device before stopping each timer. Warp input and query output buffers are resident on the selected device. The measurements exclude sample generation, JIT compilation, host transfers and result checks.

The CPU was an AMD EPYC 9B45. The GPU was an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb slice. The runs used Python 3.12.3, NumPy 2.5.5 and Warp 1.20.1. The four-core cgroup recorded 123.2 ms of aggregate throttling during C++, 62.6 ms during Warp CPU and none during CUDA. These counters include other processes. The CUDA timing held the cooperative exclusive GPU lock. No unrelated activity was visible, though MIG permissions prevented confirming hardware-wide isolation.

## Reproduce

Use the original ZIP of numerically ordered OBJ polylines and the [optional C++ bindings](../README.md#reproduce). The input archive and reference arrays are external. From the repository root, run the following commands.

```sh
mkdir -p build/interior
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --no-sync python -m benchmarks.interior sc-toolbox-data.zip --cpp build/interior/cpp.npz
uv run --no-sync python -m benchmarks.interior sc-toolbox-data.zip --device cpu --reference build/interior/cpp.npz
uv run --no-sync python -m benchmarks.interior sc-toolbox-data.zip --device cuda:0 --reference build/interior/cpp.npz
```

For a shorter run, use the same `--points-per-strip` and `--seed` in all three commands. Each run prints the individual timings, number of returned points and round-trip errors.
