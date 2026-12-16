# How much does cooperation help a disk solve?

For one smooth convex polygon with 10,000 vertices, the optimized FP64 distributed solver took **125 ms** on CUDA. It took **4.58 s** on a single CPU thread. The earlier distributed solve on CUDA took **6.98 s**. The C++ constructor still wins for a single square or irregular hexagon.

All times are milliseconds unless indicated otherwise. The solve measurements exclude inverse queries and series preparation.

## One block per polygon

Use `tile_solve_disk` when a caller kernel needs to solve and consume a map within a single block. For a large batch of independent solves, one block per polygon can also beat the distributed schedule. For a **single 1,000-gon**, the grid remains **44.5× faster** than a single block.

The [previous tile solver](https://github.com/alecjacobson/warp-sc-toolbox/tree/7716a0a) placed both half-arcs of an edge on one lane. On small polygons, the new solver divides work across edges and quadrature rows, including the rows of adaptive panels. At 128 vertices and above, a lane owns one edge and reuses a log expansion across its nodes. At 2,048 vertices it can also reuse distant contributions across groups. These schedules share the distributed solver's separation tests and its linear workspace.

| Vertices | Previous tile | Current tile | Speedup | Current grid |
|---|---:|---:|---:|---:|
| 4, square | 0.420 | 0.320 | 1.3× | 2.065 |
| 6, irregular | 15.174 | 4.051 | 3.7× | 6.814 |
| 8 | 8.155 | 1.440 | 5.7× | 1.248 |
| 16 | 15.046 | 2.876 | 5.2× | 1.352 |
| 32 | 28.259 | 7.873 | 3.6× | 1.629 |
| 64 | 48.475 | 26.295 | 1.8× | 3.316 |
| 128 | 125.241 | 40.243 | 3.1× | 2.387 |
| 256 | 469.380 | 94.527 | 5.0× | 3.185 |
| 1,000 | 6,975.143 | 723.838 | 9.6× | 16.263 |

For batches the numbers below are **total time for 256 maps**. The grid also splits adaptive quadrature rows for packed batches, cutting the irregular hexagon time from 36.43 ms to 11.95 ms.

| Vertices | Previous tile | Current tile | Current grid |
|---|---:|---:|---:|
| 4, square | 1.218 | 0.929 | 1.970 |
| 6, irregular | 45.562 | 12.130 | 11.954 |
| 32 | 84.959 | 23.704 | 26.143 |
| 128 | 377.764 | 121.528 | 170.510 |

All GPU solves above used FP64, 256 lanes, preallocated arrays and the same [inputs and tolerances](compare.py) as the baseline. Synchronized medians use nine warm trials through 32 vertices for individual solves, three otherwise. Each before/after pair converged in the same number of iterations. Maximum edge errors agreed to the displayed three significant figures, including `7.61e-12` at 1,000 vertices and `1.08e-7` on the irregular hexagon. A 10,000-vertex grid recheck took 126.16 ms with a sampled edge error of `7.61e-13`.

On a single CPU thread the tile schedule keeps direct integration below 32 vertices. The square and irregular hexagon each changed by at most 0.002 ms. At 64, 128 and 256 vertices, sharing quadrature work cut CPU times from 17.73, 64.76 and 251.43 ms to 11.61, 24.12 and 56.03 ms.

GPU runs held the cooperative exclusive lock with no visible competing activity. MIG limits visibility. The four-core cgroup recorded 121 ms cumulative throttling during the earlier 1,000-vertex run, none in the final GPU sweeps and 36 ms during the CPU retest.

## Distributed solve before and after optimization

| Vertices | Previous CUDA | Current CUDA | CUDA speedup | Current CPU | CPU / CUDA |
|---|---:|---:|---:|---:|---:|
| 32 | 8.050 | 1.635 | 4.9× | 6.47 | 4.0× |
| 64 | 14.477 | 3.323 | 4.4× | 18.96 | 5.7× |
| 128 | 27.393 | 2.384 | 11.5× | 24.98 | 10.5× |
| 256 | 53.624 | 3.168 | 16.9× | 56.66 | 17.9× |
| 512 | 106.033 | 5.652 | 18.8× | 143.67 | 25.4× |
| 1,000 | 205.938 | 16.276 | 12.7× | 397.87 | 24.4× |
| 10,000 | 6,976.819 | 125.303 | 55.7× | 4,580.96 | 36.6× |

The [first distributed optimization](https://github.com/alecjacobson/warp-sc-toolbox/tree/63330ae) builds Jacobi rules in parallel across the grid, scans angular gaps in FP64 and distributes the final complex integral across a block. Up to 127 vertices it reduces the log factors of each quadrature node, or assigns a thread per node when many small polygons already fill the GPU. On CPU the extra scheduling and scalar loop overhead made the 32- and 64-vertex grid solves slower than the previous 5.73 and 15.68 ms. For a batch of 256 identical irregular hexagons the CUDA grid went from 37.69 to 36.43 ms, and for 256 identical 32-gons it went from 33.62 to 26.16 ms. The single square still spends most of its time dispatching kernels after convergence.

Starting at 128 vertices the solver can share [logarithmic expansions](../../warp_sc/batch_expansion.py) between nodes of one edge. Starting at 2,048 it can also share distant contributions across 16 adjacent edges. The group coefficients reuse the side-length scratch space. The total storage remains about 3.3 MiB for the 10,000-gon, with no additional persistent arrays. The solver checks the angular separation at every iteration. Closely spaced vertices retain direct quadrature with adaptive subdivision.

For a point at angle δ and a source at angle φ relative to an expansion center, the log distance is the sum of the log distance at the center, `log cos(δ/2)` and `log(1 - cot(φ/2) tan(δ/2))`. The separation check limits the magnitude of the product in the final log to 1/32. Truncating its power series after 12 terms gives a log error of at most `sum(abs(beta)) / (13 × 32^13 × (1 - 1/32))` in exact arithmetic. The source sets are disjoint across expansion levels. This bound excludes rounding and quadrature error.

At 10,000 vertices the solver converged in 27 iterations before and after the change. The maximum absolute change in prevertices was `2.49e-14` and the multiplier changed by `6.75e-14` or less. The largest sampled edge displacement error was `7.61e-13`. CUDA events measured 110.94 ms in quadrature, 1.02 ms in initialization, 6.61 ms in intermediate updates, 6.67 ms in the final update and 0.34 ms in inactive launches.

The current measurements use the same inputs, hardware and repetition counts as the baseline below. The 10,000-vertex run warms up with 2,048 vertices to compile the grouped path. GPU runs held the cooperative exclusive lock. MIG limited process visibility. The four-core cgroup recorded 68 ms of cumulative throttling during the CUDA sweep and none during the separate CPU sweep. The largest row is one timed trial per device.

## Baseline before optimization

The following tables describe [the original solver and benchmark driver](https://github.com/alecjacobson/warp-sc-toolbox/tree/d3e6b61e21e7a8e6e484e73fec798ee1672cc9aa/benchmarks/solves). Use that revision to reproduce the baseline.

### Same Warp algorithm on CPU and GPU

Each row solves one polygon in a preallocated workspace. GPU timings include dispatch and synchronization. The **CPU grid / GPU grid** column isolates the change of device with the same schedule, integrator and stopping condition. A ratio above 1 favors CUDA.

| Vertices | CPU tile | CPU grid | GPU tile | GPU grid | CPU grid / GPU grid | Iterations |
|---|---:|---:|---:|---:|---:|---:|
| 4, square | 0.027 | 1.411 | 0.447 | 1.913 | 0.74× | 1 |
| 6, irregular | 0.496 | 2.004 | 15.588 | 15.075 | 0.13× | 47 |
| 8 | 0.459 | 1.284 | 8.658 | 2.037 | 0.63× | 26 |
| 16 | 1.395 | 2.360 | 16.293 | 4.146 | 0.57× | 27 |
| 32 | 5.006 | 5.731 | 30.962 | 8.050 | 0.71× | 27 |
| 64 | 17.709 | 15.678 | 53.474 | 14.477 | 1.08× | 27 |
| 128 | 64.784 | 52.529 | 135.849 | 27.393 | 1.92× | 27 |
| 256 | 251.187 | 194.295 | 490.150 | 53.624 | 3.62× | 27 |
| 512 | 973.663 | 737.770 | — | 106.033 | 6.96× | 27 |
| 1,000 | 3,797.296 | 2,742.344 | 7,060.204 | 205.938 | 13.32× | 27 |
| 10,000 | — | 269,055.206 | — | 6,976.819 | 38.56× | 27 |

A dash means unmeasured. The tile version launches one block per polygon, with a lane handling a whole edge integral. With just one polygon that occupies one streaming multiprocessor. The grid version distributes edges and quadrature nodes across blocks. It also streamlines the integrand for uncrowded arcs. Both keep the same length-ratio iteration. Each quadrature node still loops over the vertices. For a fixed order and number of panels, the work per iteration grows quadratically with vertex count.

The CPU ran serially with Warp's default setting `enable_cpu_blocks=False`. The earliest sampled size where the GPU grid beat both CPU implementations was 64 vertices on this particular family. The small difference there makes that crossover sensitive to hardware and shape. GPU tile times remained slower than the matching CPU tile times at every size tested for a single polygon.

### Isolating lane cooperation

This experiment changes only the block size of the tile kernel. The one-lane control calls the internal kernel directly because the public API starts at 32 lanes.

| Vertices | 1 CUDA lane | 256 CUDA lanes | Speedup |
|---|---:|---:|---:|
| 4 | 1.167 | 0.447 | 2.6× |
| 6 | 47.344 | 15.588 | 3.0× |
| 8 | 47.254 | 8.658 | 5.5× |
| 16 | 164.859 | 16.293 | 10.1× |
| 32 | 598.402 | 30.962 | 19.3× |

### Constructor times

These timings start with a NumPy array and include polygon creation or upload, workspace allocation and solving. The original [published comparison](https://github.com/alecjacobson/warp-sc-toolbox/blob/f7c84ed3a00da9477cc6a5685153c02c85286bfe/benchmarks/disk.py#L85) calls the direct constructor. Its [Broyden iteration](https://github.com/alecjacobson/warp-sc-toolbox/blob/f7c84ed3a00da9477cc6a5685153c02c85286bfe/warp_sc/broyden.py#L482) launches with dimension one.

| Vertices | Direct C++ CPU | Direct Warp CPU | Direct Warp GPU | New GPU tile batch | New GPU grid batch |
|---|---:|---:|---:|---:|---:|
| 4 | 0.025 | 0.388 | 1.034 | 0.704 | 2.240 |
| 6 | 0.193 | 0.488 | 13.095 | 15.846 | 15.354 |
| 8 | 0.306 | 0.538 | 18.715 | 8.925 | 2.296 |
| 16 | 2.272 | 1.498 | 136.985 | — | 4.437 |
| 32 | 20.224 | 10.163 | 1,201.709 | — | 8.330 |
| 64 | 220.599 | 103.561 | — | — | 14.758 |
| 128 | 1,628.347 | 787.927 | — | — | 27.711 |
| 256 | 13,614.681 | — | — | — | 53.857 |

Direct maps fix the last three disk prevertices. DiskBatch fixes the last one and lets the remaining freedoms depend on side lengths. The maps can differ by a disk automorphism. DiskBatch uses a different nonlinear solver and convergence criterion, so the 59× difference between C++ and a new GPU grid batch at 128 vertices includes the numerical method. Using the same grid algorithm on both devices gives 1.92×.

### Where the GPU time goes

CUDA events measured the distributed schedule separately. Each column gives the median of three profiles through 1,000 vertices and one profile for 10,000. Event instrumentation adds overhead. The final update includes a [single-lane complex integral](https://github.com/alecjacobson/warp-sc-toolbox/blob/f7c84ed3a00da9477cc6a5685153c02c85286bfe/warp_sc/batch.py#L113) to determine the map multiplier. Earlier updates place prevertices with a [serial FP64 prefix sum](https://github.com/alecjacobson/warp-sc-toolbox/blob/f7c84ed3a00da9477cc6a5685153c02c85286bfe/warp_sc/batch.py#L58).

| Vertices | Initialize | Quadrature | Intermediate updates | Final update | Inactive launches |
|---|---:|---:|---:|---:|---:|
| 6 | 0.18 | 13.88 | 0.75 | 0.37 | 0.43 |
| 128 | 0.56 | 16.17 | 3.91 | 6.78 | 0.17 |
| 1,000 | 3.57 | 120.46 | 29.13 | 52.68 | 0.17 |
| 10,000 | 34.60 | 6,099.47 | 291.44 | 550.69 | 0.21 |

At 10,000 vertices quadrature accounted for about 87% of device time. CUDA graph replay had little effect on wall time at 128 and 1,000 vertices, measuring 27.40 and 205.83 ms. On the square, which finished on its first iteration, graph replay reduced the distributed time from 1.91 to 0.60 ms.

### Throughput of small maps

For 256 simultaneous independent workspaces with identical input geometry, these are **amortized milliseconds per polygon**. They exclude allocation. The identical inputs give the device a uniform workload, so mixed sizes or convergence counts can change the result.

| Vertices | GPU tile | GPU grid |
|---|---:|---:|
| 4 | 0.0051 | 0.0076 |
| 6 | 0.1827 | 0.1472 |
| 32 | 0.3633 | 0.1313 |

### Inputs and validation

- The square and irregular hexagon match the published benchmark. Both solvers use tolerance `1e-8`, with order 8 and a cap of 100 iterations on the cooperative path.
- For N ≥ 8, use `t = exp(2πik/N)` for k from 1 to N and `w = t + 0.03 t³`. The cooperative solver uses order 12, relative side-ratio tolerance `1e-9` and a cap of 48 iterations. Direct constructors use tolerance `1e-9` and choose order 9. All solve arithmetic uses FP64.
- The final timed solve in each cooperative configuration reported success. The benchmark reads the status and checks edge errors after the timing loop. At 128 and 1,000 vertices the largest absolute edge errors from independent integration through the origin were `5.90e-11` and `7.61e-12`. For the irregular hexagon, the direct and cooperative errors were `7.42e-8` and `1.08e-7`. The stopping tolerance refers to a normalized residual, so it need not bound absolute displacement.
- Each check used all edges through 1,000 vertices. For 10,000 vertices it used 32 evenly spaced edges. For repeated polygons the status check covered the entire batch and the edge check used the first map.
- At 10,000 vertices, both devices converged in 27 iterations with maximum side-ratio error below `7e-10`. Sampled absolute edge errors were below `7.62e-13`. Comparing all 10,000 disk prevertices between devices gave a maximum absolute difference of `6.04e-14`. The multipliers differed by `4.15e-14`.

### Measurement conditions

The checkout was [f7c84ed](https://github.com/alecjacobson/warp-sc-toolbox/tree/f7c84ed3a00da9477cc6a5685153c02c85286bfe). The C++ release build used [7313bef](https://github.com/alecjacobson/sc-toolbox-cpp/tree/7313bef11b4e92f3f97c0e7f1629e531829a5539) with Eigen 3.4.0. Warp 1.20.1 ran under Python 3.12.3 with NumPy 2.5.5. C++ timing omits CUDA synchronization. Warp timings include synchronization on the selected device. The checks and JIT compilation are outside the timed interval.

Single maps use the median of nine warm trials through 32 vertices and three through 1,000. Batched results use three trials. At 10,000 vertices the CPU and GPU each ran once after a 128-vertex warmup. Hardware was an AMD EPYC 9B45 and an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb slice. Timings used 256 CUDA lanes per tile except for the one-lane control.

The GPU ran under the machine's cooperative exclusive lock. No unrelated activity was visible in process monitoring or local device handles. MIG limited process visibility, so full hardware isolation cannot be verified. The CPU quota was four cores. The C++ and Warp CPU measurement windows partly overlapped, using separate processes. Cgroup throttling increased by 0.831 s and 0.745 s respectively across those windows. GPU timing windows through 1,000 vertices recorded up to 0.212 s of cumulative throttling. These counters cover all processes in the cgroup.
The 10,000-vertex CPU window recorded 1.380 s of cumulative cgroup throttling over 269 s. The corresponding GPU timing window recorded none.

## Reproduce

Run [compare.py](compare.py) from the repository root after `uv sync --locked`. The defaults exercise both preallocated Warp solvers on CPU. The script reports `median_ms` for the entire batch and `per_map_ms` for one polygon. The edge check and optional map export happen after timing.

```bash
uv run --no-sync python benchmarks/solves/compare.py --modes direct tile grid --vertices 4 6 8 16 32 64 128
uv run --no-sync python benchmarks/solves/compare.py --modes tile grid --vertices 256 512 1000
```

For the C++ column, install the pinned Python bindings using the [C++ benchmark instructions](../README.md#reproduce), then run the following command.

```bash
uv run --no-sync python benchmarks/solves/compare.py --modes cpp --vertices 4 6 8 16 32 64 128 256
```

On Linux, [run-gpu.sh](run-gpu.sh) selects `cuda:0`, takes exclusive locks under `$HOME` shared by cooperating processes and checks for visible GPU activity before running. It requires Bash, `flock`, GNU `find` and `nvidia-smi`. Exit status 75 means the lock timed out, monitoring was unavailable or the GPU appeared busy. On a dedicated GPU you can also run the Python script with `--device cuda:0` directly.

```bash
benchmarks/solves/run-gpu.sh --modes direct lane tile grid graph newtile newgrid --vertices 4 6 8
benchmarks/solves/run-gpu.sh --modes direct lane --vertices 16 32
benchmarks/solves/run-gpu.sh --modes tile grid newgrid graph --vertices 16 32 64 128 256
benchmarks/solves/run-gpu.sh --modes tile --vertices 1000
benchmarks/solves/run-gpu.sh --modes grid graph --vertices 512 1000
benchmarks/solves/run-gpu.sh --modes grid --profile --vertices 6 128 1000
benchmarks/solves/run-gpu.sh --modes tile grid --batch 256 --vertices 4 6 32 128
```

The largest comparison takes several minutes on CPU. To check the prevertices `z` and multiplier `c` across devices, save each result to a separate archive. Replace 10000 with 128 in both commands for a quick check.

```bash
mkdir -p build/solves
uv run --no-sync python benchmarks/solves/compare.py --modes grid --vertices 10000 --save-map build/solves/cpu.npz
benchmarks/solves/run-gpu.sh --modes grid --vertices 10000 --profile --save-map build/solves/cuda.npz
uv run --no-sync python - <<'PY'
import numpy as np

with np.load("build/solves/cpu.npz") as cpu, np.load("build/solves/cuda.npz") as gpu:
    for key in ("z", "c"):
        print(key, np.max(np.abs(cpu[key] - gpu[key])))
PY
```
