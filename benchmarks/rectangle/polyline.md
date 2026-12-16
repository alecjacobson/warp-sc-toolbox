# Rectangle maps between adjacent polylines

We solved five rectangle maps and evaluated **100,000 inverse coordinates and inverse Jacobian determinants** on the original polylines. Both implementations returned finite coordinates and positive determinants for every query.

| FP64 wall time | Solve all five maps | 100,000 inverses + det J |
|---|---:|---:|
| C++ CPU | 3,710.35 ms | 14,522.42 ms |
| Warp CUDA | 9.28 ms | 0.50 ms |

Warp also spent **1.83 ms** building the five boundary tables after the solve. A single CUDA graph replay including the solve, table builds and all queries took **11.55 ms**. If the maps stay fixed, reuse the tables and pay only the query cost. C++ uses the general inverse and forward derivative. Warp uses a specialized [edge inverse](../../docs/rectangle_inverses.md#boundary-points-and-inverse-area-scale) that returns both outputs in one call. These timings compare the two available workflows. They do not isolate hardware speedup.

## How much does knowing the boundary help?

These controls used [Warp at e46f9be](https://github.com/alecjacobson/warp-sc-toolbox/tree/e46f9be97a121b633313198f42b2158dd61c190a), before the change to the general inverse's Newton initialization.

For many points known to lie strictly inside polygon edges, **use the edge inverse**. The roughly 29,000× query ratio above combines a change of algorithm with a change of hardware. To separate them, we ran both Warp methods on each device with identical maps and points. All times below are for the five maps together, after solving.

| Warp backend | General inverse + det J | Edge inverse + det J | One-time edge table build |
|---|---:|---:|---:|
| CPU | 16,758.61 ms | 33.11 ms | 19.81 ms |
| CUDA | 1,040.28 ms | 0.497 ms | 1.83 ms |

With the tables prepared, the edge method was about **2,100× faster** on CUDA. Including the table build, the first 100,000 queries took **2.33 ms**, about **447× faster** than the general inverse on the same GPU. Comparing CPU and CUDA with the *same* Warp method gives about **16×** for the general inverse and **67×** for the prepared edge inverse.

The [C++ inverse](https://github.com/alecjacobson/sc-toolbox-cpp/blob/7313bef11b4e92f3f97c0e7f1629e531829a5539/cpp/src/rinvmap.cpp#L75-L164) recognizes vertices. For other points, [`RectMap::evalinv`](https://github.com/alecjacobson/sc-toolbox-cpp/blob/7313bef11b4e92f3f97c0e7f1629e531829a5539/cpp/src/rectmap.cpp#L160-L169) uses ODE integration and projected Newton iterations. Warp's [general inverse](../../warp_sc/strip.py) uses Newton with restarts. Both general workflows evaluate the forward derivative at the end to compute det J.

Once a point is located on an edge, its preimage lies on a known interval of the rectangle boundary. Only one unknown remains, the position along that interval. The [edge method](../../warp_sc/rect_boundary.py) inverts a precomputed arclength function and uses its slope for det J. Linear interpolation between the prevertices would assume constant speed along that edge. The benchmark supplies no edge indices. Each thread locates its own edge.

Both Warp methods passed the C++ checks on all 100,000 points. On CUDA their maximum disagreement was `7.45e-10` in rectangle coordinates and `4.18e-9` relative in det J. These additional runs used three warmed CPU trials and seven warmed CUDA trials under the same timing conditions described below. The four-core cgroup recorded 0.934 ms of aggregate throttling during the Warp CPU run and none during CUDA.

## Which points count?

The [input reader](../polyline_input.py) sorts six numbered OBJ polylines from top to bottom. Each has 51 vertices. Every adjacent pair defines one simple polygon. We traverse the lower polyline left to right and the upper one right to left, joining the ends with two straight edges. All 102 vertices are retained. The one-based corner indices are `(1, 51, 52, 102)`.

We took 200 samples at fractions `(j + 0.5) / 200`, for `j = 0, …, 199`, on each of the 50 original segments of **both** sides. This gives 20,000 queries per strip. The four shared polylines are evaluated in each neighboring map. There are 60,000 distinct physical locations and 100,000 map-point pairs. No point was offset into the interior. We excluded the two added ends and all vertices, where a unique finite derivative is not guaranteed.

The native rectangle is `[-K, K] × [0, Kp]`. The lower and upper polylines map to the right and left sides, respectively, both running upward with increasing input x. We retained the OBJ coordinates in µm and used the same rectangle normalization for both solvers. For the forward map `w = f(z)`, the inverse area scale is

$$\det J_{f^{-1}}(w) = \frac{1}{|f'(z)|^2}, \qquad z=f^{-1}(w).$$

At an edge this is the limit from inside that strip. The two maps sharing a polyline can give different determinants at the same location. To convert to unit-square coordinates, divide the determinant by `2*K*Kp`.

| Strip from top | Smallest det J | Median det J | Largest det J |
|---|---:|---:|---:|
| 1 | 0.212 | 0.406 | 0.915 |
| 2 | 8.700 | 9.996 | 11.262 |
| 3 | 0.242 | 1.010 | 63.935 |
| 4 | 8.700 | 9.996 | 11.262 |
| 5 | 0.212 | 0.406 | 0.915 |

These ranges are over the sampled points in the C++ reference. The center strip has the largest variation.

## Accuracy and timing

- We checked every inverse by mapping it back to its input. Maximum distances were `1.14e-11` µm for C++ and `1.24e-10` µm for Warp. The largest absolute difference between rectangle points was `2.91e-7`. The largest relative difference between determinants was `1.33e-8`. Warp's table determinant also agreed with its direct `1 / |rect_derivative|²` to `4.01e-9` relative. Graph replay passed the same checks.
- C++ used the 0.1.0 Python bindings on an AMD EPYC 9B45, processing the five maps serially. The solve includes `Polygon` and `RectMap` construction at tolerance `1e-8`. Queries include vectorized `evalinv`, `evaldiff` and the NumPy conversion to inverse determinants. We took medians of three runs after one solve and 32 warmup queries per map.
- Warp 1.20.1 ran on an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb slice. The disk-based distributed solve failed to converge on all five strips in 120 iterations at order 10 and tolerance `1e-9`. The [channel solver](../../docs/strip_batch.md#long-channels) with order 8, tolerance `1e-10` and a 60-iteration limit converged in 21, 11, 28, 11 and 21 iterations. We used `RectBoundary(order=20)`. Order 16 failed table validation. Each query searches for its edge using only the point coordinates.
- Warp times are medians of seven synchronized runs after warmup with preallocated, resident device arrays. They exclude JIT compilation, graph capture, host transfers and verification. The GPU runs held the cooperative exclusive lock. No other GPU work was visible, though MIG permissions prevented confirming hardware-wide isolation. The four-core cgroup recorded 174 ms of aggregate throttling during the C++ run and none during Warp measurements. These counts include other processes in the cgroup.

With the same five maps, 10,000 queries took **0.19 ms** and 1,000,000 took **3.39 ms** on Warp. Full graph replays took 11.23 and 14.42 ms. Both sizes passed forward and derivative checks. The C++ comparison used 100,000 queries only.

## Reproduce

Run the [benchmark](../polyline.py) from the repository root. The input archive and reference arrays are external. Supply a ZIP of top-to-bottom, numerically prefixed OBJ files, each with one indexed `l` record and a shared strictly increasing x grid after orientation. Install the [optional C++ bindings](../README.md#reproduce) for the first command that runs Python.

```sh
mkdir -p build
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python -m benchmarks.polyline \
  sc-toolbox-data.zip --cpp build/polyline.npz --repeats 3
uv run --no-sync python -m benchmarks.polyline sc-toolbox-data.zip \
  --reference build/polyline.npz --solve-order 8 --order 20 --repeats 7 --graph
```

Omit `--reference` to run Warp alone. To change the query count, pass the same `--samples` per segment to both commands. Use `--device cpu` without `--graph` for a Warp CPU check. The benchmark rejects mismatched geometry or samples, failed solves, invalid tables, rejected queries and failed numerical checks.

To include Warp's general inverse, run the following with the same reference file. Both methods use the same solved maps within each run. The general inverse reads only map parameters, even when the edge tables have already been built.

```sh
uv run --no-sync python -m benchmarks.polyline sc-toolbox-data.zip \
  --reference build/polyline.npz --device cpu --compare-direct --repeats 3
uv run --no-sync python -m benchmarks.polyline sc-toolbox-data.zip \
  --reference build/polyline.npz --device cuda:0 --compare-direct --graph --repeats 7
```

For points strictly inside a polygon, see the [hourglass benchmark](README.md).
