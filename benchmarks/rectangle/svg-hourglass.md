# SVG hourglass to rectangle

Both implementations solved their own FP64 rectangle map for the same 100-vertex concave polygon, then inverted the same 100,000 interior points. The Warp row uses the distributed solver and the fastest tested Cauchy estimate.

| Implementation | Solve | Inverse for 100,000 points |
|---|---:|---:|
| C++ on CPU | 2,405 ms | 39,988 ms |
| Warp on CUDA | 10.31 ms | 18.41 ms |

Preparing Warp's boundary table took **6.08 ms** once per solved map. One CUDA graph replay took **34.72 ms** for the solve, preparation and all 100,000 estimates. The single-block cooperative solve alone took 448.35 ms.

## Problem setup

The inverse map sends points from the hourglass to the rectangle. Dots mark the 100 vertices and their positions on the rectangle. The four labels give the one-based corner indices. We rotated the rectangle 90° clockwise in both figures to align the corners, keeping its 6.72:1 aspect ratio.

![The same grid in a curved hourglass and a rectangle. Corners 1 and 50 lie at the lower left and right, with 100 and 51 above them.](hourglass-grid.png)

The grid shows the forward map. We evaluated `rect_map` along evenly spaced lines in the rectangle. The colored lines crowd together at the waist and spread out near the ends.

### Where the queries land

The dots show the first 1,200 benchmark queries and their `rect_cauchy_inverse` results. Each pair shares a color based on its position along the rectangle, using the same scale as the grid.

![Query points spread uniformly across the hourglass and cluster near the ends of the rectangle. Histograms below each shape show the fraction of points in ten equal-width strips.](hourglass-queries.png)

Each bar shows the fraction of **all 100,000 points** in one of ten equal-width vertical strips. Together, the two outermost strips contain **31.5%** of the queries in the hourglass and **45.9%** of the mapped points in the rectangle.

## Accuracy

The fast estimate has no per-point error guarantee. We checked round-trip distances by mapping the returned rectangle coordinates back to the polygon, scaled to width 2.

- C++ `RectMap.evalinv` returned 99,999 finite results. One interior point near the upper right corner returned NaN. The maximum round-trip error among the finite results was `1.03e-11`.
- Warp `rect_cauchy_inverse` returned 100,000 valid estimates. The 99th percentile error was `9.06e-10` and the maximum was `7.49e-9`. The largest difference from C++ in rectangle coordinates over the 99,999 comparable points was `8.92e-9`.
- For a Newton residual check on every query, [use `rect_cauchy_refined`](../../docs/rectangle_inverses.md#choose-the-inverse). It took 594.09 ms for the queries or 610.74 ms for the full graph. All 100,000 points passed, with maximum round-trip error `9.80e-11`.

## Geometry and solver settings

The SVG has two curved sides, a narrow waist and two straight ends. We sampled each curve at 50 approximately equally spaced arc lengths including both endpoints. We traversed the lower curve left to right and the upper curve right to left, leaving the straight ends intact. The one-based corners were `(1, 50, 51, 100)`. Rejection sampling from the bounding box with seed 47 gave uniformly distributed points inside the polygon. The source SVG is omitted. The [rounded and straight synthetic workloads](README.md) use different geometry.

C++ used the 0.1.0 Python bindings with `RectMap` tolerance `1e-8`. Its reported `accuracy()` was `6.24e-10`. [Warp code at the measured revision](https://github.com/alecjacobson/warp-sc-toolbox/tree/0aa24325b9987523f799efb55b3632fabe0f18cb) used `RectBatch(order=8)`, `solve(distributed=True, tol=1e-9, maxiter=90, block_dim=128)` and `RectCauchy(order=12)`. The distributed solve took 63 iterations. The maximum difference between corresponding rectangle prevertices was `1.54e-9`.

## Timing conditions

C++ ran on an AMD EPYC 9B45. Solve time includes polygon and map construction and is the median of three warmed calls. The full inverse batch ran once after a 32-point warmup and used 39.86 process CPU seconds.

Warp 1.20.1 ran on an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb slice. Times are medians of five synchronized runs after warmup with preallocated device arrays. They exclude compilation, graph capture, host transfers and accuracy checks. The benchmark held the cooperative exclusive GPU lock. No other GPU work was visible, though MIG permissions prevented confirming hardware-wide isolation.

The four-core CPU cgroup recorded 13.9 ms of aggregate throttling over the three C++ solves, 94.6 ms during C++ inversion and none during the timed Warp run. These counters include other processes in the cgroup.
