Disk solve and inverse benchmarks
=================================

These measurements separate construction, optional preprocessing and point evaluation. The two experiments use different normalizations and query distributions. Only the first compares with C++.

For the parameter solve alone, see the [CPU and CUDA comparison](solves/README.md). It covers single-lane, one-block and distributed solves, graph replay, batched throughput and per-kernel timings.

## Direct port

Each row uses 10,000 disk points sampled uniformly by area inside radius 0.75, seed 47. The C++ forward map supplies identical polygon queries to both implementations. Both constructors use their default tolerance of `1e-8`. Errors are maximum absolute preimage differences from the original disk points. Times in milliseconds are medians of five warm runs.

| Polygon | C++ build | Warp build | C++ inverse | Warp inverse with NumPy | Warp device FP64 | Warp device mixed |
|---|---:|---:|---:|---:|---:|---:|
| Unit square | 0.027 | 1.074 | 141.55 | 1.596 | 1.493 | 0.733 |
| Irregular hexagon | 0.198 | 13.048 | 238.82 | 11.543 | 11.432 | 5.262 |

| Polygon | C++ max error | Warp FP64 max error | Warp mixed max error |
|---|---:|---:|---:|
| Unit square | 1.59e-15 | 1.64e-15 | 1.18e-6 |
| Irregular hexagon | 1.06e-13 | 1.37e-10 | 1.83e-6 |

Build includes polygon creation. The two host inverse columns include NumPy input and output. Device columns use preallocated arrays and include launch and synchronization. The mixed kernel takes FP32 points and uses FP32 factor logarithms and arguments while retaining FP64 geometry, accumulation and Newton steps. The C++ and Warp inverse strategies differ. The direct Warp parameter solver runs in one thread, which makes construction expensive on CUDA.

## Large disk problems

After [optimizing the distributed solve](solves/README.md), a repeat of the 10,000-vertex, 10-million-query experiment took **125.46 ms** to solve, **47.80 ms** to prepare the series and **98.16 ms** to invert. These are medians of three warm trials. The largest sampled difference from direct inversion was `1.74e-9`. The cooperative exclusive GPU lock was held and cgroup throttling did not increase. The table below records the [original baseline](https://github.com/alecjacobson/warp-sc-toolbox/tree/d3e6b61e21e7a8e6e484e73fec798ee1672cc9aa).

Sample N equally spaced unit complex numbers `t`, ending at 1. The vertices `w = t + 0.03*t**3` form a smooth convex target. The grid-wide solve uses 12 quadrature nodes, maximum relative side-ratio error `1e-9`, at most 48 iterations and 256 lanes per tile. The adaptive side quadrature and updates use O(N) scratch space at fixed order. The largest case uses about 3.3 MiB of map and solver arrays, excluding allocator overhead. Each FP64 query adds a 16-byte input, 16-byte output and one-byte success flag.

For each solved map, build a degree-96 power series. Invert M points drawn uniformly in the interior square `[-0.45, 0.45]²` with seed 47. All queries passed the series acceptance check at a normalized forward tolerance of `1e-10`. The last column checks the first 1,024 inverse results against direct FP64 quadrature for the same solved map. It does not measure absolute error against the exact continuum map.

| Vertices | Queries | Solve | Series setup | Inverse | Max sampled difference |
|---:|---:|---:|---:|---:|---:|
| 128 | 1 million | 27.32 ms | 1.15 ms | 9.91 ms | 1.80e-9 |
| 1,000 | 20 million | 205.83 ms | 4.48 ms | 196.95 ms | 1.75e-9 |
| 10,000 | 10 million | 7,004.55 ms | 47.92 ms | 98.50 ms | 1.65e-9 |

The first two rows are medians of three measured runs. The last is a single measured run after warmup. All arrays are preallocated on device. The measurement excludes point generation, transfers, JIT compilation and the reference check. A parallel reduction of the log derivative reduced the 10,000-vertex series setup from 2,225 ms to 48 ms in successive single-run checks. The direct parameter solve and C++ bindings were not timed at these large sizes.

For the 128-gon, the optional 32×32 inverse table took 2,707 ms to build and 0.316 ms to query. It rejected 19,172 of one million points at a sampled tolerance of `1e-6`. Among the accepted points in the first 1,024 queries the largest difference was `1.44e-8`. The timing covers interpolation and status writes only. Completing the rejected queries adds work. A cell's center and edge-midpoint probes cannot bound the error everywhere in it.

Long thin polygons, nonconvex targets and queries near the boundary can behave very differently. The polynomial and lookup accelerators require convexity. As the preimage approaches the unit circle, the series tail bound can require a much higher degree. Check the returned flags.

## Reproduce

Use [disk.py](disk.py) in a local checkout. The large cases only require the normal package dependencies.

```sh
uv run python benchmarks/disk.py --vertices 128 --points 1000000 --repeats 3 --table
uv run python benchmarks/disk.py --vertices 1000 --points 20000000 --repeats 3
uv run python benchmarks/disk.py --vertices 10000 --points 10000000 --repeats 1
```

For the C++ comparison, also install the pinned Python bindings in the benchmark environment.

```sh
uv sync --locked
CMAKE_BUILD_PARALLEL_LEVEL=4 CMAKE_ARGS="-DCMAKE_POSITION_INDEPENDENT_CODE=ON" \
  uv pip install 'git+https://github.com/alecjacobson/sc-toolbox-cpp.git@7313bef11b4e92f3f97c0e7f1629e531829a5539#subdirectory=python'
uv run --no-sync python benchmarks/disk.py --cpp --points 10000
```

The measurements used Warp 1.20.1, Python 3.12.3, NumPy 2.5.5, Eigen 3.4.0 and the release C++ build. Hardware was an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb slice with 47 GiB visible to Warp. Wall-clock intervals include synchronization and exclude the initial warmup. GPU runs held a cooperative exclusive lock. No unrelated activity was visible in process monitoring or local device descriptors, but MIG restricted process visibility, so hardware-wide isolation could not be established. CPU quota was four cores. The cgroup recorded one throttled period (8.9 ms cumulative throttling) in the C++ comparison window and none during the three reported large runs.
