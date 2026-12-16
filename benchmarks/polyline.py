"""Time rectangle solves, boundary inverses and inverse Jacobian determinants."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

import warp_sc as sc
from benchmarks.hourglass import _measure
from benchmarks.polyline_input import problem


def _check(z, det, residual):
    valid = np.isfinite(z) & np.isfinite(det) & (det > 0) & np.isfinite(residual) & (residual <= 1e-7)
    print(f"verified={valid.sum()}/{valid.size} max_residual={np.max(residual):.6g}", flush=True)
    if not valid.all():
        raise ArithmeticError("Invalid inverse, nonpositive determinant or forward residual above 1e-7")


def _cpp(args, vertices, corners, points):
    import sctoolbox as cpp

    def solve():
        return [cpp.RectMap(cpp.Polygon(w), corners.tolist(), 1e-8) for w in vertices]

    def query(maps, targets):
        z = [m.evalinv(p) for m, p in zip(maps, targets, strict=True)]
        # A conformal map with complex derivative f' scales area by |f'|^2.
        det = [1 / np.abs(m.evaldiff(q)) ** 2 for m, q in zip(maps, z, strict=True)]
        return z, det

    maps = solve()
    query(maps, points[:, :32].copy())
    solves, queries = [], []
    for _ in range(args.repeats):
        start = perf_counter()
        maps = solve()
        solves.append(1000 * (perf_counter() - start))
        accuracy = np.array([m.accuracy() for m in maps])
        if not np.isfinite(accuracy).all() or np.max(accuracy) > 1e-6:
            raise ArithmeticError(f"Unusable C++ map with accuracy {accuracy}")
        start = perf_counter()
        z, det = query(maps, points)
        queries.append(1000 * (perf_counter() - start))
        print(f"cpp solve_ms={solves[-1]:.4f} query_ms={queries[-1]:.4f}", flush=True)
    z = np.stack(z).reshape(points.shape)
    det = np.stack(det).reshape(points.shape)
    back = np.stack([m.eval(q) for m, q in zip(maps, z, strict=True)]).reshape(points.shape)
    residual = np.abs(back - points)
    _check(z, det, residual)
    print(f"cpp median_solve_ms={median(solves):.4f} median_query_ms={median(queries):.4f}")
    np.savez(
        args.cpp,
        vertices=vertices,
        corners=corners,
        points=points,
        z=z,
        det=det,
        residual=residual,
        solve_ms=solves,
        query_ms=queries,
        accuracy=accuracy,
    )


def _reference(path, vertices, corners, points):
    with np.load(path, allow_pickle=False) as ref:
        for key, values in (("vertices", vertices), ("corners", corners), ("points", points)):
            if not np.array_equal(ref[key], values):
                raise ValueError(f"C++ reference has different {key}")
        z, det, residual = ref["z"], ref["det"], ref["residual"]
        if any(a.shape != points.shape for a in (z, det, residual)):
            raise ValueError("Expected one C++ inverse, determinant and residual per point")
        _check(z, det, residual)
        return z, det


@wp.kernel(enable_backward=False)
def _query_kernel(
    tables: wp.array[sc.RectBoundaryData],
    points: wp.array2d[wp.vec2d],
    z: wp.array2d[wp.vec2d],
    det: wp.array2d[wp.float64],
    valid: wp.array2d[bool],
):
    b, i = wp.tid()
    result, area, ok = sc.rect_boundary_inverse(tables[b], points[b, i])
    z[b, i] = result
    det[b, i] = area
    valid[b, i] = ok


@wp.kernel(enable_backward=False)
def _direct_kernel(
    tables: wp.array[sc.RectBoundaryData],
    points: wp.array2d[wp.vec2d],
    z: wp.array2d[wp.vec2d],
    det: wp.array2d[wp.float64],
    valid: wp.array2d[bool],
):
    b, i = wp.tid()
    # Use the same solved map without consulting the boundary coefficients.
    mapping = tables[b].mapping
    result, ok = sc.rect_inverse(mapping, points[b, i])
    area = wp.float64(wp.nan)
    if ok:
        area = wp.float64(1) / wp.length_sq(sc.rect_derivative(mapping, result))
    z[b, i] = result
    det[b, i] = area
    valid[b, i] = ok


@wp.kernel(enable_backward=False)
def _verify_kernel(
    tables: wp.array[sc.RectBoundaryData],
    points: wp.array2d[wp.vec2d],
    z: wp.array2d[wp.vec2d],
    det: wp.array2d[wp.float64],
    residual: wp.array2d[wp.float64],
    det_error: wp.array2d[wp.float64],
):
    b, i = wp.tid()
    m = tables[b].mapping
    p = z[b, i]
    residual[b, i] = wp.length(sc.rect_map(m, p) - points[b, i])
    det_error[b, i] = wp.abs(wp.length_sq(sc.rect_derivative(m, p)) * det[b, i] - wp.float64(1))


def _warp(args, vertices, corners, points):
    reference = _reference(args.reference, vertices, corners, points) if args.reference else None
    batch = sc.RectBatch([sc.as_complex(w) for w in vertices], [corners] * len(vertices), order=args.solve_order)
    prepared = [sc.RectBoundary(m, order=args.order, initialize=False) for m in batch.maps]
    tables = wp.array([a.data for a in prepared], dtype=sc.RectBoundaryData)
    p = sc.as_complex(points).reshape(points.shape)
    z = wp.empty_like(p)
    det = wp.empty(points.shape, dtype=wp.float64)
    valid = wp.empty(points.shape, dtype=bool)
    residual = wp.empty_like(det)
    det_error = wp.empty_like(det)

    def solve():
        batch.solve_channel(tol=1e-10, maxiter=60)

    def prepare():
        for a in prepared:
            a.refresh()

    def query():
        wp.launch(_query_kernel, points.shape, [tables, p, z, det, valid])

    def direct():
        wp.launch(_direct_kernel, points.shape, [tables, p, z, det, valid])

    def check_solve(_):
        if not batch.status.numpy().all():
            raise ArithmeticError(f"Channel solve failed {batch.diagnostics.numpy()}")

    def check_tables(_):
        if not all(a.data.valid.numpy()[0] for a in prepared):
            raise ArithmeticError("Boundary table failed validation. Check the map or raise --order.")

    def check_queries(_):
        if not valid.numpy().all():
            raise ArithmeticError(f"Rejected {np.count_nonzero(~valid.numpy())} boundary queries")

    def report():
        wp.launch(_verify_kernel, points.shape, [tables, p, z, det, residual, det_error])
        result, area = sc.to_numpy(z), det.numpy()
        _check(result, area, residual.numpy())
        error = np.max(det_error.numpy())
        print(f"max_det_rel_vs_derivative={error:.6g}")
        if not np.isfinite(error) or error > 1e-7:
            raise ArithmeticError("Determinant differs from the direct derivative by more than 1e-7 relative")
        if reference is not None:
            coordinates, expected = reference
            print(
                f"cpp_max_coordinate_diff={np.max(abs(result - coordinates)):.6g} "
                f"cpp_max_det_rel_diff={np.max(abs(area / expected - 1)):.6g}"
            )
            np.testing.assert_allclose(result, coordinates, atol=1e-6, rtol=0)
            np.testing.assert_allclose(area, expected, atol=0, rtol=1e-6)

    solve_ms = _measure(solve, args.repeats, check_solve)
    prep_ms = _measure(prepare, args.repeats, check_tables)
    query_ms = _measure(query, args.repeats, check_queries)
    print(f"Warp solve_ms={solve_ms:.4f} prepare_ms={prep_ms:.4f} query_ms={query_ms:.4f}")
    print("iterations", batch.diagnostics.numpy()["iterations"])
    report()
    if args.graph:
        with wp.ScopedCapture() as graph:
            solve()
            prepare()
            query()
        elapsed = _measure(lambda: wp.capture_launch(graph.graph), args.repeats)
        check_solve(None)
        check_tables(None)
        check_queries(None)
        print(f"Warp graph_ms={elapsed:.4f}")
        report()
    if args.compare_direct:
        edge_z, edge_det = sc.to_numpy(z).copy(), det.numpy().copy()
        direct_ms = _measure(direct, args.repeats, check_queries)
        print(f"Warp direct_query_ms={direct_ms:.4f}")
        report()
        print(
            f"edge_vs_direct_max_coordinate_diff={np.max(abs(edge_z - sc.to_numpy(z))):.6g} "
            f"edge_vs_direct_max_det_rel_diff={np.max(abs(edge_det / det.numpy() - 1)):.6g}"
        )


def main():
    """Run one implementation on all adjacent pairs in a ZIP of numbered OBJ lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--samples", type=int, default=200, help="Midpoint samples per segment per adjacent map")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--solve-order", type=int, default=8, help="Quadrature order for the Warp channel solve")
    parser.add_argument("--order", type=int, default=20, help="Boundary series order per half-edge")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--compare-direct", action="store_true", help="Also time Warp's general inverse and derivative on the same maps"
    )
    parser.add_argument("--graph", action="store_true", help="Also measure solve, setup and queries in one CUDA graph")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpp", type=Path, metavar="OUTPUT.npz", help="Time C++ and save the reference")
    mode.add_argument("--reference", type=Path, metavar="INPUT.npz", help="Check Warp answers against C++")
    args = parser.parse_args()
    if args.repeats < 1 or args.samples < 1:
        parser.error("Choose positive --samples and --repeats")
    if args.cpp and args.cpp.suffix != ".npz":
        parser.error("Use an .npz file for the C++ reference")
    if args.cpp and args.compare_direct:
        parser.error("--compare-direct requires Warp")
    if args.graph and (args.cpp or not wp.get_device(args.device).is_cuda):
        parser.error("--graph requires Warp on CUDA")
    vertices, corners, points = problem(args.archive, args.samples)
    print(
        f"maps={len(vertices)} vertices_per_map={vertices.shape[1]} queries={points.size} repeats={args.repeats}",
        flush=True,
    )
    if args.cpp:
        _cpp(args, vertices, corners, points)
    else:
        with wp.ScopedDevice(args.device):
            _warp(args, vertices, corners, points)


if __name__ == "__main__":
    main()
