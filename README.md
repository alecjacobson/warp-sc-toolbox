warp-sc-toolbox
===============

A **Warp port** of the Schwarz–Christoffel Toolbox for conformal maps onto polygonal regions. Solve a map once, then call its forward map, inverse or derivative from your own [NVIDIA Warp](https://github.com/NVIDIA/warp) kernels. The same maps accept NumPy complex arrays in Python.

![Orthogonal grids mapped to seven polygonal regions](examples/gallery.png)

*The first panel shows the disk grid. The other seven show images of grids from the respective canonical domains. Rendered with this package by [gallery.py](examples/gallery.py).*

This is a port of [alecjacobson/sc-toolbox-cpp](https://github.com/alecjacobson/sc-toolbox-cpp), itself a port of [Toby Driscoll’s MATLAB toolbox](https://github.com/tobydriscoll/sc-toolbox). The algorithms and the MATLAB reference values come from that work. For the mathematics see *Schwarz–Christoffel Mapping* by Driscoll and Trefethen and the [original toolbox guide](https://tobydriscoll.net/project/sc-toolbox/).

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

The direct constructors reproduce the toolbox normalization. They use dense FP64 solves intended for small problems. For a bounded, simple CCW polygon without a repeated closing vertex, `DiskBatch` has a second solver with **linear storage** at fixed quadrature order.

```python
batch = sc.DiskBatch([sc.as_complex(square.vertex)], order=12)
solved = batch.solve(tol=1e-9, maxiter=100, distributed=True)
series = sc.DiskSeries(batch.maps[0], degree=96, initialize=False)
ready = series.refresh()
```

- `tile_solve_disk(work, lane, tol, maxiter)` uses a whole block per polygon. See [device.py](examples/device.py) for a caller kernel solving two different polygons and a separate per-point inverse kernel. For a few large polygons, `distributed=True` spreads quadrature over many blocks. Both variants return device flags. Check each flag before using a map.
- The cooperative solver adjusts positive angular gaps to match normalized edge lengths. It fixes the last prevertex at 1. Its other two normalization freedoms depend on the initial side lengths. Expect different preimages from the direct constructor. Each iteration costs O(N²) for fixed quadrature order and panel count. The stopping criterion is the maximum relative mismatch of normalized side lengths.
- For a **convex** target with many interior queries, call `z, ok = sc.series_inverse(series.data, point, wp.float64(1e-10))`. Each Newton iteration costs O(degree) independent of vertex count. Smooth maps can skip negligible terms within the same error budget. Acceptance checks the normalized forward residual plus a truncation bound. This excludes floating-point, center quadrature and map-solve error. Near the boundary, handle `False` explicitly with `inverse_map`. See the [captured pipeline test](tests/test_series.py).
- `DiskInverseTable` offers bicubic interpolation for convex targets. `lookup_inverse` returns the point, a **sampled** error estimate and an acceptance flag. Use `refine_inverse` for Newton refinement with a direct inverse on unusable cells. Rebuild the table or refresh the series after changing the map.
- For CUDA graph replay, allocate first and warm up the kernels. Capture the solve, optional series refresh and queries. Update the input arrays in place and keep the batch alive. The convenience constructors and NumPy conversions synchronize with the host.

### More device solvers

- [Half-plane and exterior batches](docs/canonical_batch.md) accept bounded polygons, support both one-block and distributed schedules, and report convergence and prevertex spacing on device.
- [Cross-ratio disk batches](docs/crdisk_batch.md) rebuild the chart graph on device and share quadrature across a block. Allocate for the required split vertex count before graph capture.
- [Strip and rectangle batches](docs/strip_batch.md) take one-based end or corner indices. Both support one-block and distributed solves.
- [Annulus batches](docs/annulus_batch.md) take a pair of counterclockwise boundaries per map. The dense Newton solve uses quadratic workspace and targets modest contour sizes.

The [boundary stress test](docs/stress.md) exercises direct inverse queries on nonconvex polygons with up to 10,000 vertices. It also shows how to check for a failed solve before starting queries.

### Precision and differentiation

FP64 is the default. For well-resolved polygons, [DiskBatch32](docs/precision.md) solves the disk parameters entirely in FP32. Check for `DiskStatus32.OK` before using a result. Conversion to FP64 query data preserves the original solve error. The smooth 10,000-gon exceeded the FP32 angle resolution in testing.

For FP32 points on an FP64 map, `forward_map_mixed`, `inverse_map_mixed` and `derivative_mixed` support the disk, half-plane and exterior. They evaluate factor logarithms and angles in FP32 and retain FP64 geometry, accumulation and Newton steps.

Warp Tape differentiates the seven FP64 forward and inverse query functions with respect to regular interior query points on a fixed map. The [accelerated inverses](docs/sensitivity.md#accelerated-inverse-queries) also support point gradients. The series uses its polynomial slope, the table uses the derivatives of the bicubic interpolant, and a refined inverse uses the reciprocal map derivative.

For small direct disk, half-plane and exterior maps, `factor = sc.MapSensitivity(m)` factors the implicit system once. Use `factor.direction(dw)` for a shape derivative or `factor.parameter_vjp(seed)` to propagate a gradient on the real solve parameters back to the polygon vertices. See the [shape examples](docs/sensitivity.md) for device kernels and CUDA graph replay.

## Performance

On one RTX PRO 6000 Blackwell MIG slice, 10,000 irregular-hexagon inverse queries took **11.5 ms** via the Warp NumPy API and **238.8 ms** via the C++ bindings. Constructing that small map took 13.0 ms in Warp and 0.20 ms in C++. Reuse the map across batches.

The direct constructor solves the nonlinear system in one thread. For a single large polygon, `DiskBatch.solve(distributed=True)` spreads quadrature across the GPU. On smooth convex polygons with 128, 1,000 and 10,000 vertices the GPU ran **10.5×, 24.4× and 36.6×** faster than the same Warp solver on one CPU thread. For a batch of 256 smooth 128-gons, one block per polygon took **122 ms** versus **171 ms** distributed. See the [solve comparison](benchmarks/solves/README.md) for timings, numerical checks and the normalization used by the C++ constructor.

For a smooth convex 10,000-gon, the distributed GPU solve fell from **6.98 s to 125 ms**. Preparing the inverse series took **3.1 ms** and inverting **10 million interior points** on device took **14.4 ms**, down from 48 ms and 98 ms respectively. The largest difference against the direct inverse on a 1,024-point sample was `1.74e-9`. See [benchmarks](benchmarks/README.md) for inputs, accuracy, timing boundaries and hardware limitations.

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
