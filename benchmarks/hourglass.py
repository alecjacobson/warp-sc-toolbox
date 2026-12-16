"""Time FP64 rectangle solves and inverses on a nonconvex 100-vertex hourglass."""

import argparse
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
import warp as wp

import warp_sc as sc


def problem(count=100_000, waist=0.25, *, straight=False):
    """Sample the polygon interior by rejection from its bounding box using seed 47."""
    if straight:
        # Include the two waist vertices and keep 100 vertices in total.
        t = np.linspace(-1, 1, 27)
        u = np.linspace(-1, 1, 25)
        side = waist + (1 - waist) * np.abs(t)
        cap = np.ones_like(u)
    else:
        t = u = np.linspace(-1, 1, 26)
        side = waist + (1 - waist) * np.sin(0.5 * np.pi * t) ** 2
        cap = 1 + 0.1 * (1 - t * t)
    w = np.r_[
        side[:-1] + 1j * t[:-1],
        -u[:-1] + 1j * cap[:-1],
        -side[:-1] - 1j * t[:-1],
        u[:-1] - 1j * cap[:-1],
    ]
    rng = np.random.default_rng(47)
    points = []
    while sum(a.size for a in points) < count:
        x, y = rng.uniform(-1, 1, (2, count))
        if not straight:
            y *= 1.1
        inside = (np.abs(x) < np.interp(y, t, side)) & (np.abs(y) < np.interp(x, u, cap))
        points.append(x[inside] + 1j * y[inside])
    return w, (1, len(t), 51, 50 + len(t)), np.concatenate(points)[:count]


def _inverse_kernel(data_type, inverse):
    # Specialize one point per thread without runtime method dispatch.
    @wp.kernel(module="unique", enable_backward=False)
    def invert_kernel(data: data_type, points: wp.array[wp.vec2d], out: wp.array[wp.vec2d], status: wp.array[bool]):
        i = wp.tid()
        z, ok = inverse(data, points[i])
        out[i] = z
        status[i] = ok

    return invert_kernel


@wp.kernel(enable_backward=False)
def _residual_kernel(
    m: sc.StripData,
    points: wp.array[wp.vec2d],
    z: wp.array[wp.vec2d],
    status: wp.array[bool],
    errors: wp.array[wp.float64],
):
    i = wp.tid()
    if status[i]:
        errors[i] = wp.length(sc.rect_map(m, z[i]) - points[i])
    else:
        errors[i] = wp.float64(wp.nan)


def _report(name, elapsed_ms, z, flags, errors, reference=None, *, graph=False):
    """Report failures explicitly and calculate error statistics over accepted results."""
    label = "graph_pipeline_ms" if graph else "inverse_ms"
    message = f"{name} {label}={elapsed_ms:.4f} success={flags.sum()}/{flags.size}"
    if not np.isfinite(z[flags]).all() or not np.isfinite(errors[flags]).all():
        raise ArithmeticError(f"{message} returned a nonfinite accepted value or reprojection")
    if flags.any():
        mid, p99, worst = np.percentile(errors[flags], [50, 99, 100])
        message += f" residual_median={mid:.3g} residual_p99={p99:.3g} residual_max={worst:.3g}"
        message += f" residual_above_1e-7={np.count_nonzero(errors[flags] > 1e-7)}"
    if reference is not None:
        both = flags & np.isfinite(reference)
        message += f" cpp_compared={both.sum()}/{flags.size}"
        if both.any():
            difference = np.abs(z[both] - reference[both])
            message += f" cpp_z_max={np.max(difference):.3g} cpp_z_p99={np.percentile(difference, 99):.3g}"
    print(message, flush=True)


def _load_reference(path, vertices, corners, points):
    with np.load(path, allow_pickle=False) as arrays:
        for key, expected in (("vertices", vertices), ("corners", corners), ("queries", points)):
            if key not in arrays or arrays[key].shape != np.shape(expected):
                raise ValueError(f"Missing or misshapen C++ reference input {key}")
            np.testing.assert_allclose(arrays[key], expected, rtol=0, atol=2e-15, err_msg=f"Mismatched {key}")
        if "failed" in arrays and arrays["failed"].any():
            raise ArithmeticError("Reference contains failed C++ inverses")
        reference = arrays["z"].reshape(-1)
    if reference.shape != points.shape:
        raise ValueError("C++ reference must contain one z coordinate per query")
    return reference


def _measure(action, repeats, check=None):
    """Warm up once, then time dispatch and completion with validation outside each sample."""
    value = action()
    wp.synchronize_device()
    if check:
        check(value)
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        value = action()
        wp.synchronize_device()
        samples.append(1000 * (perf_counter() - start))
        if check:
            check(value)
    return median(samples)


def _warp(args, vertices, corners, points):
    reference = _load_reference(args.cpp_reference, vertices, corners, points) if args.cpp_reference else None
    batch = sc.RectBatch([sc.as_complex(vertices)], [corners], order=args.solve_order)
    m = batch.maps[0]
    x = sc.as_complex(points)
    out = wp.empty_like(x)
    status = wp.empty(x.size, dtype=bool)
    errors = wp.empty(x.size, dtype=wp.float64)
    print(
        f"Warp {args.device} solve_order={args.solve_order} tol={args.tol} maxiter={args.maxiter} "
        f"block_dim={args.block_dim} repeats={args.repeats}",
        flush=True,
    )

    def check_solve(solved):
        if not solved.numpy()[0]:
            raise ArithmeticError(f"Rectangle solve failed: {batch.diagnostics.numpy()[0]}")

    # Use the final distributed solution for every inverse method.
    for distributed in (False, True):
        elapsed = _measure(
            lambda distributed=distributed: batch.solve(
                args.tol, args.maxiter, args.block_dim, distributed=distributed
            ),
            args.repeats,
            check_solve,
        )
        info = batch.diagnostics.numpy()[0]
        name = "distributed" if distributed else "tile"
        print(
            f"{name} solve_ms={elapsed:.4f} iterations={info['iterations']} "
            f"ratio_error={info['error']:.3g} min_gap={info['min_gap']:.3g}",
            flush=True,
        )

    if args.save_map:
        np.savez(
            args.save_map,
            w=sc.to_numpy(m.w),
            beta=m.beta.numpy(),
            z=sc.to_numpy(m.rect_z),
            constant=sc.to_numpy(m.constant)[0],
            strip_length=m.periods.numpy()[0, 0],
            qdat=m.qdat.numpy(),
            points=points,
            corners=corners,
        )

    def run(name, data, inverse, preparation=None):
        kernel = _inverse_kernel(data._cls, inverse)

        def query():
            wp.launch(kernel, x.size, inputs=[data, x], outputs=[out, status])

        def report(elapsed, *, graph=False):
            wp.launch(_residual_kernel, x.size, inputs=[m, x, out, status], outputs=[errors])
            _report(name, elapsed, sc.to_numpy(out), status.numpy(), errors.numpy(), reference, graph=graph)

        report(_measure(query, args.repeats))
        if args.graph:
            with wp.ScopedCapture() as capture:
                batch.solve(args.tol, args.maxiter, args.block_dim, distributed=True)
                if preparation is not None:
                    preparation.refresh()
                query()
            elapsed = _measure(lambda: wp.capture_launch(capture.graph), args.repeats)
            check_solve(batch.status)
            if preparation is not None:
                check_refresh(preparation.data.valid)
            report(elapsed, graph=True)

    if "direct" in args.methods:
        run("direct", m, sc.rect_inverse)
    if "cauchy" in args.methods or "refined" in args.methods:
        accelerator = sc.RectCauchy(m, order=args.order, initialize=False)

        def check_refresh(ready):
            if not ready.numpy()[0]:
                raise ArithmeticError("Cauchy preparation failed")

        elapsed = _measure(accelerator.refresh, args.repeats, check_refresh)
        print(f"cauchy order={args.order} refresh_ms={elapsed:.4f}", flush=True)
        if "cauchy" in args.methods:
            run("cauchy", accelerator.data, sc.rect_cauchy_inverse, accelerator)
        if "refined" in args.methods:
            run("refined", accelerator.data, sc.rect_cauchy_refined, accelerator)


def _cpp(args, vertices, corners, points):
    import sctoolbox as cpp

    def build():
        return cpp.RectMap(cpp.Polygon(vertices), list(corners), args.cpp_tol)

    def measure(action):
        wall = []
        cpu = []
        for _ in range(args.repeats):
            cpu_start = process_time()
            start = perf_counter()
            value = action()
            wall.append(perf_counter() - start)
            cpu.append(process_time() - cpu_start)
            if wall[0] >= 30:
                break
        return value, wall, cpu

    warm = build()
    sample = warm.evalinv(points[:32])
    print(f"cpp warmup accuracy={warm.accuracy():.6g} finite={np.isfinite(sample).sum()}/{len(sample)}", flush=True)
    mapping, build_s, build_cpu_s = measure(build)
    if not np.isfinite(mapping.accuracy()) or not np.isfinite(mapping.prevertex).all():
        raise ArithmeticError("Unusable C++ map")
    print(
        f"cpp tol={args.cpp_tol} build_ms={1000 * median(build_s):.4f} samples={len(build_s)} "
        f"accuracy={mapping.accuracy():.3g} strip_length={mapping.strip_length:.9g}",
        flush=True,
    )
    if mapping.accuracy() > 100 * args.cpp_tol:
        raise ArithmeticError("C++ map accuracy exceeds 100 times the requested tolerance, skipping queries")
    z, inverse_s, inverse_cpu_s = measure(lambda: mapping.evalinv(points))
    z = np.asarray(z).reshape(-1)
    np.savez(
        args.cpp,
        vertices=vertices,
        corners=corners,
        queries=points,
        z=z,
        prevertex=mapping.prevertex,
        constant=mapping.constant,
        strip_length=mapping.strip_length,
        accuracy=mapping.accuracy(),
        build_s=build_s,
        build_cpu_s=build_cpu_s,
        inverse_s=inverse_s,
        inverse_cpu_s=inverse_cpu_s,
    )
    print(f"saved={args.cpp} inverse_samples={len(inverse_s)}", flush=True)
    flags = np.isfinite(z)
    errors = np.full(z.size, np.nan)
    if flags.any():
        errors[flags] = np.abs(mapping.eval(z[flags]) - points[flags])
    _report("cpp", 1000 * median(inverse_s), z, flags, errors)


def main():
    """Generate one reproducible workload and run either C++ or Warp."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waist", type=float, default=0.25, help="Nominal waist half-width")
    parser.add_argument("--straight", action="store_true", help="Use straight sides with two sharp waist vertices")
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument(
        "--repeats", type=int, default=3, help="Warm trials (C++ stops after a first trial of 30s or more)"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--graph", action="store_true", help="Also time whole CUDA graph replays from solve to queries")
    parser.add_argument("--order", type=int, default=12, help="Cauchy quadrature order")
    parser.add_argument("--solve-order", type=int, default=8, help="Warp rectangle solve quadrature order")
    parser.add_argument("--tol", type=float, default=1e-11, help="Warp disk side-ratio tolerance")
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--block-dim", type=int, choices=[32, 64, 128, 256, 512], default=256)
    methods = ("direct", "cauchy", "refined")
    parser.add_argument("--methods", nargs="+", choices=methods, default=methods)
    parser.add_argument("--save-map", type=Path, help="Export the distributed solution and points for native rinvmap")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpp", type=Path, metavar="OUTPUT.npz", help="Run the C++ bindings and save the reference")
    mode.add_argument("--cpp-reference", type=Path, metavar="INPUT.npz", help="Compare Warp coordinates to the C++ run")
    parser.add_argument("--cpp-tol", type=float, default=1e-8)
    args = parser.parse_args()
    if not 0 < args.waist <= 1 or args.count < 1 or args.repeats < 1:
        parser.error("Require 0 < waist <= 1 and positive count and repeats")
    if args.graph and (args.cpp or not wp.get_device(args.device).is_cuda):
        parser.error("--graph requires Warp on CUDA")
    if args.cpp and args.save_map:
        parser.error("--save-map requires a Warp solve")
    if args.cpp_reference and args.save_map and args.cpp_reference.resolve() == args.save_map.resolve():
        parser.error("Choose a separate output file for --save-map")
    vertices, corners, points = problem(args.count, args.waist, straight=args.straight)
    print(f"vertices={vertices.size} queries={points.size} waist={args.waist} corners={corners}", flush=True)
    for name, data in (("vertices", vertices), ("queries", points)):
        print(f"{name} sha256={hashlib.sha256(data.tobytes()).hexdigest()}", flush=True)
    if args.cpp:
        _cpp(args, vertices, corners, points)
    else:
        with wp.ScopedDevice(args.device):
            _warp(args, vertices, corners, points)


if __name__ == "__main__":
    main()
