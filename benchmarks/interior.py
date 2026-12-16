"""Compare rectangle construction and interior inverse queries on the same strips."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

import warp_sc as sc
from benchmarks.hourglass import _report
from benchmarks.polyline_input import interior_problem


def _measure(label, action, repeats, *, device=None):
    """Return the last result and all warm, synchronized wall times in milliseconds."""
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = action()
        if device is not None:
            wp.synchronize_device(device)
        times.append(1000 * (perf_counter() - start))
        print(f"{label}_ms={times[-1]:.4f}", flush=True)
    print(f"median_{label}_ms={median(times):.4f}", flush=True)
    return result, times


def _cpp(args, vertices, corners, points):
    import sctoolbox as cpp

    def solve():
        return [cpp.RectMap(cpp.Polygon(row), corners.tolist(), 1e-8) for row in vertices]

    def inverse(maps, targets):
        return [m.evalinv(row) for m, row in zip(maps, targets, strict=True)]

    inverse(solve(), points[:, :32].copy())
    maps, solves = _measure("solve", solve, args.repeats)
    accuracy = np.array([m.accuracy() for m in maps])
    if not np.isfinite(accuracy).all() or np.max(accuracy) > 1e-6:
        raise ArithmeticError(f"Unusable C++ maps with accuracy {accuracy}")
    result, queries = _measure("inverse", lambda: inverse(maps, points), args.repeats)
    z = np.stack(result).reshape(points.shape)
    valid = np.isfinite(z)
    errors = np.full(points.shape, np.nan)
    for i, m in enumerate(maps):
        mask = valid[i]
        if mask.any():
            errors[i, mask] = np.abs(np.asarray(m.eval(z[i, mask])).ravel() - points[i, mask])
    _report("cpp", median(queries), z, valid, errors)
    np.savez(
        args.cpp,
        vertices=vertices,
        corners=corners,
        points=points,
        z=z,
        residual=errors,
        accuracy=accuracy,
        solve_ms=solves,
        inverse_ms=queries,
    )


def _reference(path, vertices, corners, points):
    with np.load(path, allow_pickle=False) as data:
        for name, values in (("vertices", vertices), ("corners", corners), ("points", points)):
            if not np.array_equal(data[name], values):
                raise ValueError(f"C++ reference has different {name}")
        z = data["z"]
        if z.shape != points.shape:
            raise ValueError("Expected one C++ rectangle coordinate per point")
        return z


@wp.kernel(enable_backward=False)
def _inverse_kernel(
    work: wp.array[sc.StripWork],
    points: wp.array2d[wp.vec2d],
    z: wp.array2d[wp.vec2d],
    valid: wp.array2d[bool],
):
    b, i = wp.tid()
    result, ok = sc.rect_inverse(work[b].data, points[b, i])
    z[b, i] = result
    valid[b, i] = ok


@wp.kernel(enable_backward=False)
def _residual_kernel(
    work: wp.array[sc.StripWork],
    points: wp.array2d[wp.vec2d],
    z: wp.array2d[wp.vec2d],
    valid: wp.array2d[bool],
    residual: wp.array2d[wp.float64],
):
    b, i = wp.tid()
    if valid[b, i]:
        residual[b, i] = wp.length(sc.rect_map(work[b].data, z[b, i]) - points[b, i])
    else:
        residual[b, i] = wp.float64(wp.nan)


def _warp(args, vertices, corners, points):
    reference = _reference(args.reference, vertices, corners, points) if args.reference else None
    w = [sc.as_complex(row) for row in vertices]
    p = sc.as_complex(points).reshape(points.shape)
    z = wp.empty_like(p)
    valid = wp.empty(points.shape, dtype=bool)
    errors = wp.empty(points.shape, dtype=wp.float64)

    def solve():
        batch = sc.RectBatch(w, [corners] * len(w), order=8)
        batch.solve_channel(tol=1e-10, maxiter=60)
        return batch

    def check_solve(batch):
        if not batch.status.numpy().all():
            raise ArithmeticError(f"Channel solve failed {batch.diagnostics.numpy()}")

    warm = solve()
    check_solve(warm)
    wp.launch(_inverse_kernel, (len(w), min(32, points.shape[1])), [warm.work, p, z, valid])
    wp.synchronize_device()
    batch, _ = _measure("solve", solve, args.repeats, device=p.device)
    check_solve(batch)
    print("iterations", batch.diagnostics.numpy()["iterations"])

    def inverse():
        wp.launch(_inverse_kernel, points.shape, [batch.work, p, z, valid])

    _, queries = _measure("inverse", inverse, args.repeats, device=p.device)
    wp.launch(_residual_kernel, points.shape, [batch.work, p, z, valid, errors])
    _report(args.device, median(queries), sc.to_numpy(z), valid.numpy(), errors.numpy(), reference)


def main():
    """Run one CPU or CUDA implementation on a reproducible interior workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--points-per-strip", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpp", type=Path, metavar="OUTPUT.npz", help="Run C++ on CPU and save the reference")
    mode.add_argument("--reference", type=Path, metavar="INPUT.npz", help="Compare Warp with a saved C++ run")
    args = parser.parse_args()
    if args.repeats < 1 or args.points_per_strip < 1 or args.seed < 0:
        parser.error("Use positive repeat and point counts and a nonnegative seed")
    if args.cpp and (args.cpp.suffix != ".npz" or args.device != "cpu"):
        parser.error("--cpp requires an .npz output path and --device cpu")
    vertices, corners, points = interior_problem(args.archive, args.points_per_strip, args.seed)
    print(f"maps={len(vertices)} vertices_per_map={vertices.shape[1]} queries={points.size}", flush=True)
    if args.cpp:
        _cpp(args, vertices, corners, points)
    else:
        with wp.ScopedDevice(args.device):
            _warp(args, vertices, corners, points)


if __name__ == "__main__":
    main()
