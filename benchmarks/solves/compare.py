"""Time the disk parameter solve on the polygons used by the Warp SC benchmarks."""

import argparse
from itertools import pairwise
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

import warp_sc as sc
from warp_sc.batch import _advance, _nodes, _solve_kernel, _start
from warp_sc.canonical import _edge_integral
from warp_sc.core import C, D, mul


@wp.kernel(enable_backward=False)
def check_edges_kernel(mapping: sc.MapData, errors: wp.array[D]):
    """Integrate selected edges through the origin independently of the ratio tests."""
    k = wp.tid()
    n = mapping.w.shape[0]
    i = k * n // errors.shape[0]
    j = (i + 1) % n
    edge = mul(mapping.c[0], _edge_integral(mapping, i, j, C()))
    errors[k] = wp.length(edge - (mapping.w[j] - mapping.w[i]))


def problem(n):
    """Return vertices, tolerance, quadrature order and iteration limit."""
    if n == 4:
        return np.array([0, 1, 1 + 1j, 1j], complex), 1e-8, 8, 100
    if n == 6:
        return np.array([4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j], complex), 1e-8, 8, 100
    t = np.exp(2j * np.pi * np.arange(1, n + 1) / n)
    return t + 0.03 * t**3, 1e-9, 12, 48


def measure(action, device, repeats, warmup=True):
    """Time synchronized wall clock and return the last solve for validation."""
    if warmup:
        result = action()
    if device:
        wp.synchronize_device(device)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = action()
        if device:
            wp.synchronize_device(device)
        times.append(1000 * (perf_counter() - start))
    return median(times), result


def profile_grid(batch, n, order, tol, limit, repeats):
    """Break down the CUDA schedule with one event at each kernel boundary."""
    for _ in range(repeats):
        events = [wp.Event(enable_timing=True) for i in range(2 * limit + 2)]
        wp.record_event(events[0])
        wp.launch_tiled(_start, inputs=[batch.work, batch.status], dim=1, block_dim=256)
        wp.record_event(events[1])
        for iteration in range(limit):
            wp.launch(_nodes, dim=(1, order, n), inputs=[batch.work])
            wp.record_event(events[2 * iteration + 2])
            wp.launch_tiled(_advance, inputs=[batch.work, tol, iteration, batch.status], dim=1, block_dim=256)
            wp.record_event(events[2 * iteration + 3])
        wp.synchronize_device()
        if not batch.status.numpy()[0]:
            raise ArithmeticError("Profiled solve failed to converge")
        last = 2 * batch._storage[0].iterations.numpy()[0]
        spans = [wp.get_event_elapsed_time(a, b, synchronize=False) for a, b in pairwise(events)]
        print(
            f"n={n} start_ms={spans[0]:.3f} nodes_ms={sum(spans[1:last:2]):.3f} "
            f"updates_ms={sum(spans[2:last:2]):.3f} final_ms={spans[last]:.3f} "
            f"inactive_ms={sum(spans[last + 1 :]):.3f} total_ms={sum(spans):.3f}"
        )


def run_case(mode, device, n, count, profile=False, save_map=None):
    """Measure one solver configuration with all numerical checks outside the timer."""
    vertices, tol, order, limit = problem(n)
    repeats = 9 if n <= 32 and count == 1 else 3
    if mode in ("cpp", "direct"):
        if mode == "cpp":
            import sctoolbox as cpp

            def build():
                return cpp.DiskMap(cpp.Polygon(vertices), tol)
        else:

            def build():
                return sc.DiskMap(sc.Polygon(vertices, device=device), tol)

        milliseconds, mapping = measure(build, None if mode == "cpp" else device, repeats)
        if not np.isfinite(mapping.prevertex).all() or not np.isfinite(mapping.constant) or mapping.constant == 0:
            raise ArithmeticError("Invalid direct solution")
        edge_error = mapping.accuracy()
        metrics = ""
    else:

        def allocate():
            # Independent workspaces with the same read-only polygon.
            return sc.DiskBatch([sc.as_complex(vertices, device)] * count, order=order)

        batch = allocate()

        def solve():
            if mode == "lane":
                # Diagnostic only. DiskBatch.solve requires block_dim >= 32.
                wp.launch_tiled(
                    _solve_kernel,
                    dim=1,
                    inputs=[batch.work, tol, limit, batch.status],
                    block_dim=1,
                    device=device,
                )
                return batch
            if mode == "graph":
                wp.capture_launch(capture.graph)
                return batch
            target = allocate() if mode in ("newtile", "newgrid") else batch
            target.solve(tol, limit, block_dim=256, distributed=mode in ("grid", "newgrid"))
            return target

        if mode == "graph":
            batch.solve(tol, limit, block_dim=256, distributed=True)
            wp.synchronize_device(device)
            with wp.ScopedCapture(device=device) as capture:
                batch.solve(tol, limit, block_dim=256, distributed=True)

        if n == 10000:
            warm_vertices, _, _, _ = problem(128)
            warmup = sc.DiskBatch([sc.as_complex(warm_vertices, device)], order=order)
            warmup.solve(tol, limit, block_dim=256, distributed=True)
            repeats = 1
        milliseconds, result = measure(solve, device, repeats, warmup=n != 10000)
        if not result.status.numpy().all():
            raise ArithmeticError("DiskBatch failed to converge")
        work = result._storage[0]
        iterations = work.iterations.numpy()[0]
        residual = work.error.numpy()[0]
        metrics = f" iterations={iterations} ratio_error={residual:.3g}"
        errors = wp.empty(32 if n == 10000 else n, dtype=D, device=device)
        wp.launch(check_edges_kernel, errors.size, inputs=[result.maps[0], errors], device=device)
        edge_error = errors.numpy().max()
        if save_map:
            mapping = result.maps[0]
            np.savez(save_map, z=sc.to_numpy(mapping.z), c=sc.to_numpy(mapping.c))
        if profile:
            profile_grid(result, n, order, tol, limit, 1 if n == 10000 else 3)
    if not np.isfinite(edge_error):
        raise ArithmeticError("Nonfinite edge error")
    print(
        f"{'cpu' if mode == 'cpp' else device} {mode} n={n} batch={count} "
        f"median_ms={milliseconds:.5f} per_map_ms={milliseconds / count:.6f} "
        f"samples={repeats} edge_error={edge_error:.3g}{metrics}",
        flush=True,
    )


def main():
    """Run the selected benchmark cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--vertices", nargs="+", type=int, default=[4, 6, 32, 128])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--profile", action="store_true", help="Also record per-kernel CUDA events for a grid solve")
    parser.add_argument("--save-map", metavar="FILE", help="Save a single grid solution as a NumPy .npz archive")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["tile", "grid"],
        choices=["cpp", "direct", "lane", "tile", "grid", "graph", "newtile", "newgrid"],
    )
    args = parser.parse_args()
    modes = set(args.modes)
    if args.save_map and (args.modes != ["grid"] or len(args.vertices) != 1 or args.batch != 1):
        parser.error("Use --save-map with one polygon size, --modes grid and a batch size of one")
    if args.profile and (args.device == "cpu" or modes != {"grid"} or args.batch != 1):
        parser.error("Use --profile with a single CUDA grid solve")
    if args.batch <= 0 or min(args.vertices) < 3:
        parser.error("Supply at least three vertices and a positive batch size")
    if args.device == "cpu" and modes.intersection(("lane", "graph")):
        parser.error("The single CUDA lane and graph experiments require CUDA")
    if args.batch > 1 and modes.intersection(("lane", "cpp", "direct")):
        parser.error("The single-lane and constructor experiments require a batch size of one")
    if 10000 in args.vertices and (modes != {"grid"} or args.batch != 1):
        parser.error("The 10,000-vertex measurement uses a single grid solve after a 128-vertex warmup")
    if modes == {"cpp"}:
        for n in args.vertices:
            run_case("cpp", "cpu", n, 1)
        return
    with wp.ScopedDevice(args.device):
        for n in args.vertices:
            for mode in args.modes:
                run_case(mode, args.device, n, args.batch, args.profile, args.save_map)


if __name__ == "__main__":
    main()
