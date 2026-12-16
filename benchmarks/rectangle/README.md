# Hourglass to rectangle

See the [SVG hourglass benchmark](svg-hourglass.md) for independent C++ and Warp solves on a curved bow tie with straight ends.

The [interior strip comparison](interior.md) measures the original C++ library, Warp CPU and Warp CUDA on the same five maps and 100,000 interior points.

For points on the boundary, see the [polyline benchmark](polyline.md) covering five adjacent strips and 100,000 inverses with Jacobian determinants.

Each [workload](../hourglass.py) has 100 counterclockwise vertices and 100,000 polygon points sampled uniformly by area by rejection from the bounding box, seed 47. These are synthetic simple polygons. A self-intersecting boundary would require a different problem specification. See the [rectangle inverse guide](../../docs/rectangle_inverses.md) for the caller kernel and status checks.

- **Rounded** uses 25 segments on each side. The two sides follow a squared sine and the ends follow parabolas. The waist is 25.3% of the end width. The corners are `(1, 26, 51, 76)`.
- **Straight** uses 26 segments along each indented side and 24 along each flat end. Two sharp reentrant vertices form a waist 10% of the end width. The corners are `(1, 27, 51, 77)`. All collinear samples are retained.

## Results

These FP64 timings in milliseconds include the distributed solve, boundary preparation and queries as separate measurements. Each graph replay includes all three stages. Both inverse methods returned all 100,000 points on both polygons. The maximum residual is the largest measured round-trip distance in polygon coordinates, checked outside the timed runs.

| Polygon | Solve | Prepare | Estimate | Estimate graph | Max residual | Refined | Refined graph | Max residual after refinement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rounded | 5.45 | 5.97 | 18.39 | 29.74 | 9.08e-10 | 330.27 | 341.46 | 9.98e-11 |
| Straight | 8.53 | 4.97 | 30.31 | 43.71 | 2.05e-8 | 325.42 | 338.96 | 1.00e-10 |

The runs used the settings and hardware described below, with `--methods cauchy refined`. The four-core cgroup recorded no throttling in either run. Distributing adaptive quadrature across blocks and sharing each boundary sample among eight CUDA lanes reduced solve and preparation time. Clustering the samples more tightly near acute corners reduced the maximum error on the straight polygon.

## Shared-map comparison with C++

The following measurements were taken at [d4ae5ac](https://github.com/alecjacobson/warp-sc-toolbox/commit/d4ae5ac84b7a0ba19340c30928dd4133e9caa483), before those changes. They preserve the comparison with the direct inverses on the exact maps exported to C++.

All times are milliseconds. The two `RectBatch` schedules solve the same FP64 problem using order eight, 256 lanes per block and a limit of 100 iterations. The distributed result supplies every inverse, including native C++.

| Polygon | Side-ratio tolerance | Iterations | One block | Distributed | Cauchy order per half-edge | Prepare |
|---|---:|---:|---:|---:|---:|---:|
| Rounded | 1e-11 | 49 | 77.97 | 7.73 | 12 | 7.66 |
| Straight | 1e-9 | 73 | 477.73 | 14.46 | 20 | 7.08 |

**Queries** reuse a solved map and any prepared table. **Graph** times one CUDA graph replay containing the distributed solve, any preparation and all queries. **Residual** is the maximum absolute distance between a polygon query and the forward map of the returned rectangle point, checked outside timing. For C++ the forward check uses native `rmap`. The estimate has no per-point accuracy guarantee.

| Polygon | Method | Queries | Graph | Failed | Max residual |
|---|---|---:|---:|---:|---:|
| Rounded | C++ `rinvmap` | 34,696 | — | 0 | 1.03e-12 |
| Rounded | Warp `rect_inverse` | 2,353 | 2,361 | 0 | 1.00e-10 |
| Rounded | Warp `rect_cauchy_inverse` | 18.38 | 33.71 | 0 | 9.08e-10 |
| Rounded | Warp `rect_cauchy_refined` | 330.87 | 347.58 | 0 | 9.97e-11 |
| Straight | C++ `rinvmap` | 27,382 | — | 7 | — |
| Straight | Warp `rect_inverse` | 1,961 | 1,976 | 0 | 9.99e-11 |
| Straight | Warp `rect_cauchy_inverse` | 30.45 | 51.96 | 0 | 3.93e-8 |
| Straight | Warp `rect_cauchy_refined` | 429.61 | 451.18 | 0 | 1.00e-10 |

On the rounded case the largest differences from C++ in **rectangle coordinates** were `2.44e-9` for the estimate and `2.13e-9` for both direct and refined inverses. The straight case produced seven native failure flags and four nonfinite results. The harness rejects that run as a reference. All Warp methods returned finite results for every point on both inputs. These measurements describe the sampled interior points. Errors elsewhere can be larger.

### Why use a shared solve?

The standalone C++ constructor on the rounded polygon took 275.93 s in one warmed run. Its reported `accuracy()` was 2.626, and only 29 of 32 warmup inverses were finite. We excluded this solution. The timings above isolate query performance using the same verified inputs on both sides. There is no valid end-to-end C++ speedup for that case.

A smaller reproducer for the constructor issue is a unit square with two extra vertices on its top edge. With the installed C++ Python bindings (`0.1.0`), the two top prevertices came back in reversed order and `accuracy()` was 0.815. The binary does not expose a source revision. The [pinned source](https://github.com/alecjacobson/sc-toolbox-cpp/blob/7313bef11b4e92f3f97c0e7f1629e531829a5539/cpp/src/rparam.cpp#L85-L113) reconstructs increasing short-side coordinates on a top edge that runs right to left. The native query timings use a fresh build of the pinned source below.

```python
import numpy as np
import sctoolbox as cpp

w = np.array([1, 1+1j, 0.75+1j, 0.25+1j, 1j, 0], dtype=np.complex128)
m = cpp.RectMap(cpp.Polygon(w), [1, 2, 5, 6], 1e-8)
print(m.accuracy(), m.prevertex[2:4].real)
```

### Measurement conditions

Warp 1.20.1 on an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb slice, driver 595.91.07. Warp times are median wall times over three synchronized runs after warmup with preallocated, device-resident arrays. They exclude allocation, compilation, graph capture, host transfers and residual reporting. The benchmarks held the machine's cooperative exclusive GPU lock. No other GPU workloads were visible during the activity checks. MIG permissions limit process visibility, so hardware-wide isolation could not be verified.

Native C++ used GCC 13.3.0 Release, Eigen 3.4.0 and one CPU thread on an AMD EPYC 9B45. The full native calls used 34.78 and 27.39 process CPU seconds respectively. Each measurement window shared a four-core CPU quota. The cgroup recorded 208 and 44 ms of aggregate throttling during the two Warp runs, 87 and 85 ms around the native runs, and 13.55 s during the standalone C++ build of the map. Those counters also include other processes in the cgroup.

## Reproduce

Run both Warp cases from the repository root. Omit `--graph` on CPU. For the optional, slow C++ constructor check, run `uv run python benchmarks/hourglass.py --cpp build/rectangle/constructor.npz` with the [C++ bindings installed](../README.md#reproduce). The benchmark raises if the reported map error exceeds 100 times the requested tolerance.

```sh
uv run python benchmarks/hourglass.py --graph
uv run python benchmarks/hourglass.py --graph --straight --waist 0.1 --tol 1e-9 --order 20
```

## Compare native C++ on the same map

Use this optional CPU harness to run the native C++ inverse on the parameters
exported by [the hourglass benchmark](../hourglass.py). Both implementations
use the same vertices, rectangle prevertices, exponents, multiplier, strip
length, quadrature rule and polygon queries. The C++ run skips construction
of a second map.

### Build

Run these commands from the Warp repository root. Use CMake 3.18 or newer,
a C++17 compiler and the Eigen 3.4.0 headers. If you already have the
[pinned upstream source](https://github.com/alecjacobson/sc-toolbox-cpp/tree/7313bef11b4e92f3f97c0e7f1629e531829a5539),
point `SC_CPP` at its `cpp` directory and skip the checkout.

~~~sh
git clone --no-checkout https://github.com/alecjacobson/sc-toolbox-cpp.git build/sc-toolbox-cpp
git -C build/sc-toolbox-cpp checkout --detach 7313bef11b4e92f3f97c0e7f1629e531829a5539
cmake -S benchmarks/rectangle -B build/rectangle -DCMAKE_BUILD_TYPE=Release \
  -DSC_CPP="$PWD/build/sc-toolbox-cpp/cpp"
cmake --build build/rectangle --config Release --parallel 4
~~~

If CMake cannot find Eigen, add `-DEIGEN_INCLUDE_DIR=/path/to/eigen3` to the
configure command. The directory must contain `Eigen/Core`. The harness
compiles the upstream sources required by `rinvmap` and `rmap`. It uses
NumPy and Python's `ctypes` without the upstream Python bindings.

### Run

~~~sh
uv run python benchmarks/hourglass.py --methods cauchy --save-map build/rectangle/solved.npz
uv run python benchmarks/rectangle/measure.py build/rectangle/solved.npz \
  build/rectangle/native.npz --library build/rectangle/runner.so
uv run python benchmarks/hourglass.py --cpp-reference build/rectangle/native.npz
~~~

Use the actual shared library path on your platform, such as `runner.dylib`
or `Release/runner.dll`. The default hourglass has 100 vertices, waist
half-width 0.25, 100,000 queries and an order-eight map. For a small CPU
check, add `--device cpu --count 128` to **both** hourglass commands.

The harness warms up on the first 32 queries and times one full
`sctoolbox::rinvmap` call with the native defaults. It uses ODE initialization
and up to ten Newton iterations at tolerance `1e-8`. The reported wall and
process CPU seconds exclude loading, conversion, warmup and the separate
`rmap` reprojection check.

The script reports median, 99th percentile and maximum absolute reprojection
error in polygon coordinates. It rejects native failure flags, nonfinite
answers and maximum residuals above `1e-7`. A successful run saves
`vertices`, `corners`, `queries`, inverse coordinates `z`, the boolean
`failed` mask, `residual`, `wall_s` and `cpu_s`. The final hourglass command
checks the input arrays and compares the returned rectangle coordinates.

To reproduce the straight case, append `--straight --waist 0.1 --tol 1e-9 --order 20` to the Warp export command. The native harness reports timing and failure counts in its exception if the queries fail. Use separate output paths for each case.
