warp-sc-toolbox
===============

A **Warp port** of the Schwarz–Christoffel Toolbox for conformal maps onto polygonal regions. Solve a map once, then call its forward map, inverse or derivative from your own [NVIDIA Warp](https://github.com/NVIDIA/warp) kernels. The same maps accept NumPy complex arrays in Python.

[Basic usage](#basic-usage) · [Choosing a disk inverse](#choosing-a-disk-inverse) · [Rectangle inverses](#choosing-a-rectangle-inverse) · [Batched solves](#many-polygons-and-many-queries) · [Performance](#performance)

![Orthogonal grids mapped to seven polygonal regions](examples/gallery.png)

*The first panel shows the disk grid. The other seven show images of grids from the respective canonical domains. Rendered with this package by [gallery.py](examples/gallery.py).*

This is a port of [alecjacobson/sc-toolbox-cpp](https://github.com/alecjacobson/sc-toolbox-cpp), itself a port of [Toby Driscoll’s MATLAB toolbox](https://github.com/tobydriscoll/sc-toolbox). The direct algorithms and MATLAB reference values come from that work. The cooperative solvers, disk series and inverse lookup table are additions to the Warp port. For the mathematics see *Schwarz–Christoffel Mapping* by Driscoll and Trefethen and the [original toolbox guide](https://tobydriscoll.net/project/sc-toolbox/).

## What's ported

| Map | Canonical domain | Target | Warp forward / inverse |
|---|---|---|---|
| `DiskMap` | unit disk | polygon interior | `forward_map` / `inverse_map` |
| `HplMap` | upper half-plane | polygon interior | `forward_map` / `inverse_map` |
| `ExterMap` | punctured disk | polygon exterior | `forward_map` / `inverse_map` |
| `StripMap` | infinite strip | polygon interior | `strip_map` / `strip_inverse` |
| `RectMap` | rectangle | generalized quadrilateral | `rect_map` / `rect_inverse` |
| `CrDiskMap` | disk, cross ratios | polygon interior | `crmap` / `crinvmap` |
| `AnnulusMap` | annulus | doubly connected region | `annulus_map` / `annulus_inverse_map` |

Also included are `Polygon`, `Moebius`, `Composite`, Gauss–Jacobi quadrature, the Broyden solver with hook steps or line search, elliptic functions and rectangle shape derivatives. The numerical kernels are written in Warp. Python handles allocation, input normalization and orchestration. The C++ library, SciPy and MATLAB are unnecessary at runtime.

## Install

Requires Python 3.11+, Warp 1.20.1+ and NumPy. Works on CPU and CUDA.

```sh
pip install git+https://github.com/alecjacobson/warp-sc-toolbox.git
```

From a local checkout, `uv sync --locked` installs the package and test dependencies. Warp compiles kernels on first use.

## Basic usage

```python
import numpy as np
import warp_sc as sc

square = sc.Polygon([0, 1, 1 + 1j, 1j])  # add device="cpu" to select CPU
m = sc.DiskMap(square)
z = np.array([0, 0.5 + 0.25j, -0.3 + 0.6j])
w = m.eval(z)
back, ok = m.evalinv(w, return_status=True)
print(m.accuracy(), w, back, ok, m.evaldiff(z))
```

`Polygon` normalizes orientation to counterclockwise. Explicit angles are in units of π. Strip ends and rectangle corners are **one-based**, as in `StripMap(poly, (1, 4))` and `RectMap(poly, (1, 2, 3, 4))`. Rectangle maps support `eval_raw`, `vertex_deriv` and continuation via `RectMap(oldmap, polygon)`.

### Choosing a disk inverse

**Both C++ and Warp support nonconvex polygons.** Start with `m.evalinv(w, return_status=True)` in Python or pass `m.data` to a Warp kernel and call `sc.inverse_map(mapping, point)` per thread. Both use direct inversion. Only the optional series and lookup table require a **convex target polygon**.

| Workload | Call in a kernel | Extra setup |
|---|---|---|
| [General use](docs/disk_inverses.md#direct-inversion), including nonconvex polygons and near-boundary points | `inverse_map` | None |
| [Many interior points](docs/disk_inverses.md#series-with-direct-retry) in a bounded convex polygon | `series_inverse` | `DiskSeries` |
| [Fast interpolation](docs/disk_inverses.md#lookup-and-refinement) on a fixed bounded convex polygon | `lookup_inverse` | `DiskInverseTable` |
| [Newton refinement](docs/disk_inverses.md#lookup-and-refinement) using the same table | `refine_inverse` | `DiskInverseTable` |
| [FP32 point arrays](docs/precision.md) on an FP64 map, including nonconvex polygons | `inverse_map_mixed` | None |

Check the map solve before issuing queries. A valid interior point can still fail the series or lookup check. The [disk inverse guide](docs/disk_inverses.md) shows how to retry those points on device and explains what each tolerance measures.

### Choosing a rectangle inverse

To send polygon points to a rectangle, give `RectBatch` four **one-based** corners and call an inverse function. For one large polygon, start with `batch.solve(distributed=True)`. For a long channel bounded by two polylines joined by single edges, use [`batch.solve_channel()`](docs/strip_batch.md#long-channels).

| Workload | Call in a kernel | Extra setup |
|---|---|---|
| A few points or exact vertices | `rect_inverse(mapping, point)` | None |
| Many points on open edges, including inverse det J | `rect_boundary_inverse(table, point)` | `RectBoundary` |
| Many interior points, approximate | `rect_cauchy_inverse(table, point)` | `RectCauchy` |
| Many interior points, Newton residual check | `rect_cauchy_refined(table, point)` | Same table |

The Cauchy estimate uses a boundary integral and has no per-point error guarantee. Start with refinement on new interior workloads. See the [rectangle inverse guide](docs/rectangle_inverses.md) for device code, accuracy checks and CUDA graph replay.

### Calling from a kernel

Complex points are `wp.vec2d(real, imag)`. The arrays in `m.data` stay on the selected device. Each thread can invert a point without allocating per-query scratch arrays or calling back to Python.

```python
import warp as wp

@wp.kernel
def invert(mapping: sc.MapData, points: wp.array[wp.vec2d],
           out: wp.array[wp.vec2d], valid: wp.array[bool]):
    i = wp.tid()
    point, success = sc.inverse_map(mapping, points[i])
    out[i] = point
    valid[i] = success

points = sc.as_complex(w, m.device)
out = wp.empty_like(points)
valid = wp.empty(points.size, dtype=bool, device=m.device)
wp.launch(invert, dim=points.size, inputs=[m.data, points],
          outputs=[out, valid], device=m.device)
print(sc.to_numpy(out), valid.numpy())
```

Call the functions in the table with `(m.data, point)`. The first five inverse functions return a point and success flag. Cross-ratio and annulus inverses return a point with NaN on failure. Use `derivative`, `strip_derivative`, `rect_derivative`, `crderiv` or `annulus_derivative` for the complex forward derivative. Host `evalinv` returns just the points by default. An invalid annulus inverse raises.

### Many polygons and many queries

The direct constructors use the toolbox normalization. They use dense FP64 solves intended for small problems. For a bounded, simple CCW polygon without a repeated closing vertex, `DiskBatch` has a second solver with **linear storage** at fixed quadrature order.

```python
batch = sc.DiskBatch([sc.as_complex(square.vertex, square.device)], order=12)
solved = batch.solve(tol=1e-9, maxiter=100, distributed=True)
mapping = batch.maps[0]  # Pass both mapping and solved to the query kernel.
```

- `tile_solve_disk(work, lane, tol, maxiter)` uses a whole block per polygon. See [device.py](examples/device.py) for a caller kernel solving two different polygons and a separate per-point inverse kernel. For a few large polygons, `distributed=True` spreads quadrature over many blocks. Both variants return device flags. Check each flag before using a map.
- The cooperative solver adjusts positive angular gaps to match normalized edge lengths. It fixes the last prevertex at 1. Its other two normalization freedoms depend on the initial side lengths. Expect different preimages from the direct constructor. Each iteration costs O(N²) for fixed quadrature order and panel count. The stopping criterion is the maximum relative mismatch of normalized side lengths.
- Either schedule produces the same kind of `MapData`. Choose the [inverse method](#choosing-a-disk-inverse) separately. For CUDA graph replay, allocate first and warm up the kernels. Capture the solve, optional [series refresh and queries](docs/disk_inverses.md#series-with-direct-retry). Update the input arrays in place and keep the batch alive. The convenience constructors and NumPy conversions synchronize with the host.

### More device solvers

- [Half-plane and exterior batches](docs/canonical_batch.md) accept bounded polygons, support both one-block and distributed schedules, and report convergence and prevertex spacing on device.
- [Cross-ratio disk batches](docs/crdisk_batch.md) rebuild the chart graph on device and share quadrature across a block. Allocate for the required split vertex count before graph capture.
- [Strip and rectangle batches](docs/strip_batch.md) take one-based end or corner indices. Both support one-block and distributed solves.
- [Annulus batches](docs/annulus_batch.md) take a pair of counterclockwise boundaries per map. The dense Newton solve uses quadratic workspace and targets modest contour sizes.

### Precision and differentiation

FP64 is the default. For well-resolved polygons, [DiskBatch32](docs/precision.md) solves the disk parameters entirely in FP32. Check for `DiskStatus32.OK` before using a result. Conversion to FP64 query data preserves the original solve error. The smooth 10,000-gon exceeded the FP32 angle resolution in testing.

For FP32 points on an FP64 map, `forward_map_mixed`, `inverse_map_mixed` and `derivative_mixed` support the disk, half-plane and exterior. They evaluate factor logarithms and angles in FP32 and retain FP64 geometry, accumulation and Newton steps.

Warp Tape differentiates the seven FP64 forward and inverse query functions with respect to regular interior query points on a fixed map. The [accelerated inverses](docs/sensitivity.md#accelerated-inverse-queries) also support point gradients. The series uses its polynomial slope, the table uses the derivatives of the bicubic interpolant, and a refined inverse uses the reciprocal map derivative.

For small direct disk, half-plane and exterior maps, `factor = sc.MapSensitivity(m)` factors the implicit system once. Use `factor.direction(dw)` for a shape derivative or `factor.parameter_vjp(seed)` to propagate a gradient on the real solve parameters back to the polygon vertices. See the [shape examples](docs/sensitivity.md) for device kernels and CUDA graph replay.

## Performance

For a 100-vertex nonconvex hourglass, a distributed rectangle solve took **5.45 ms** and boundary preparation took **5.97 ms**. On the same GPU, 100,000 polygon-to-rectangle queries took **18.39 ms** for estimates or **330 ms** with refinement. The largest measured polygon-space residuals were `9.08e-10` and `9.98e-11`, respectively. Replaying the solve, preparation and estimates in one CUDA graph took **29.74 ms**. See the [hourglass comparison](benchmarks/rectangle/README.md) for a sharper waist and a comparison with direct Warp and C++ inverses.

For [100,000 interior points in five long strips](benchmarks/rectangle/interior.md), the original C++ library took **31.40 s** to invert the points. Warp's general inverse took **10.10 s** on the same CPU and **349 ms** on CUDA. Constructing and solving all five maps took **3.71 s**, **458 ms** and **10.75 ms**, respectively.

For [points on the polylines](benchmarks/rectangle/polyline.md), the channel solve took **9.28 ms**, boundary preparation **1.83 ms** and 100,000 edge inverses with Jacobian determinants **0.50 ms**. The complete CUDA graph took **11.55 ms**. The C++ toolbox took **3.71 s** to solve and **14.52 s** to query the same points with its general inverse. [Comparing both Warp methods](benchmarks/rectangle/polyline.md#how-much-does-knowing-the-boundary-help) on the same GPU, the general inverse took **1.04 s** for those queries before the Newton initialization change.

On one RTX PRO 6000 Blackwell MIG slice, 10,000 irregular-hexagon inverse queries took **11.5 ms** via the Warp NumPy API and **238.8 ms** via the C++ bindings. Constructing that small map took 13.0 ms in Warp and 0.20 ms in C++. Reuse the map across batches.

The direct constructor solves the nonlinear system in one thread. For a single large polygon, `DiskBatch.solve(distributed=True)` spreads quadrature across the GPU. On smooth convex polygons with 128, 1,000 and 10,000 vertices the GPU ran **10.5×, 24.4× and 36.6×** faster than the same Warp solver on one CPU thread. For a batch of 256 smooth 128-gons, one block per polygon took **122 ms** versus **171 ms** distributed. See the [solve comparison](benchmarks/solves/README.md) for timings, numerical checks and the normalization used by the C++ constructor.

For a smooth convex 10,000-gon, the distributed GPU solve fell from **6.98 s to 125 ms**. Preparing `DiskSeries` took **3.1 ms** and `series_inverse` took **14.4 ms** for **10 million interior points** on device. All passed the series check. The timing excludes direct retries. The largest difference against the direct inverse on a 1,024-point sample was `1.74e-9`. See the [series benchmark](benchmarks/README.md#large-disk-problems) for the query distribution and the [nonconvex stress test](docs/stress.md) for direct round-trip checks.

## Tests and reference values

```sh
uv run pytest -q
uv run python examples/device.py
uv run --with matplotlib python examples/gallery.py
```

The suite exercises all 244 records in the 22 [MATLAB golden files](tests/gold) from [sc-toolbox-cpp at 7313bef](https://github.com/alecjacobson/sc-toolbox-cpp/tree/7313bef11b4e92f3f97c0e7f1629e531829a5539), plus its [29 Python tests](tests/test_upstream.py) with the import changed. Numerical checks use the per-case tolerances. Some records specify a size or finiteness pattern. Nonlinear solver tests compare roots and check failure reporting instead of reproducing numeric termination codes.

## Limitations

- Nonlinear solves can fail on crowded prevertices, long thin regions or very thin annuli. The cross-ratio map inherits the unsupported narrow-channel re-triangulation case. Infinite vertices require explicit angles and separated finite edges. The annulus map requires bounded polygons.
- Inverse initialization, adaptive integration and internal solver options differ in places from the reference. Disk, half-plane, strip and rectangle queries use Newton restarts. Exterior queries use ODE continuation. The Python API exposes the map families and tested operations, with different internal data structures from C++.
- Batched maps require bounded inputs. Each solver documents its normalization and diagnostics. Shape sensitivities require fixed normalization, finite vertices, geometric angles and no flat corners or slits. Mixed precision queries have no Tape contract. See the [roadmap](https://github.com/alecjacobson/warp-sc-toolbox/issues/1).

## License

See [LICENSE](LICENSE). The original MATLAB toolbox is copyright Tobin A. Driscoll.
