"""Compare direct inverses to sc-toolbox-cpp or exercise large device-resident problems."""

import argparse
import statistics
import time

import numpy as np
import warp as wp

import warp_sc as sc


@wp.kernel(enable_backward=False)
def _direct(mapping: sc.MapData, x: wp.array[wp.vec2d], y: wp.array[wp.vec2d], ok: wp.array[bool]):
    i = wp.tid()
    result, valid = sc.inverse_map(mapping, x[i])
    y[i] = result
    ok[i] = valid


@wp.kernel(enable_backward=False)
def _mixed(mapping: sc.MapData, x: wp.array[wp.vec2f], y: wp.array[wp.vec2f], ok: wp.array[bool]):
    i = wp.tid()
    result, valid = sc.inverse_map_mixed(mapping, x[i])
    y[i] = result
    ok[i] = valid


@wp.kernel(enable_backward=False)
def _series(series: sc.DiskSeriesData, x: wp.array[wp.vec2d], y: wp.array[wp.vec2d], ok: wp.array[bool]):
    i = wp.tid()
    result, valid = sc.series_inverse(series, x[i], wp.float64(1.0e-10))
    y[i] = result
    ok[i] = valid


@wp.kernel(enable_backward=False)
def _lookup(table: sc.DiskInverseData, x: wp.array[wp.vec2d], y: wp.array[wp.vec2d], ok: wp.array[bool]):
    i = wp.tid()
    result, estimate, valid = sc.lookup_inverse(table, x[i], wp.float64(1.0e-6))
    y[i] = result
    ok[i] = valid


def measure(action, repeats):
    """Warm once and time synchronized wall clock in milliseconds."""
    result = action()
    wp.synchronize_device()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = action()
        wp.synchronize_device()
        samples.append(1000 * (time.perf_counter() - start))
    return statistics.median(samples), result


def queries(operation, state, points, repeats):
    if operation is _mixed:
        x = wp.array(np.ascontiguousarray(points, dtype=np.complex64).view(np.float32).reshape(-1, 2), dtype=wp.vec2f)
    else:
        x = sc.as_complex(points)
    out = wp.empty_like(x)
    ok = wp.empty(x.size, dtype=bool)

    def launch():
        wp.launch(operation, x.size, inputs=[state, x, out, ok])

    elapsed, _ = measure(launch, repeats)
    flags = ok.numpy()
    if not flags.all() and operation is _lookup:
        print(f"lookup rejected {np.count_nonzero(~flags)} of {len(points)} points", flush=True)
    elif not flags.all():
        raise ArithmeticError(f"{operation.key} failed {np.count_nonzero(~flags)}/{len(points)} queries")
    return elapsed, out


def reference(repeats, count):
    import sctoolbox as cpp

    rng = np.random.default_rng(47)
    z = 0.75 * np.sqrt(rng.random(count)) * np.exp(2j * np.pi * rng.random(count))
    for w in ([0, 1, 1 + 1j, 1j], [4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j]):
        vertices = np.array(w, dtype=complex)
        build_cpu, m_cpu = measure(lambda: cpp.DiskMap(cpp.Polygon(vertices)), repeats)
        build_gpu, m_gpu = measure(lambda: sc.DiskMap(sc.Polygon(vertices)), repeats)
        points = m_cpu.eval(z)
        t_cpu, base = measure(lambda: m_cpu.evalinv(points), repeats)
        t_host, host = measure(lambda: m_gpu.evalinv(points), repeats)
        t_gpu, out = queries(_direct, m_gpu.data, points, repeats)
        t_mixed, single = queries(_mixed, m_gpu.data, points, repeats)
        values = sc.to_numpy(out)
        mixed = single.numpy().view(np.complex64).reshape(-1)
        np.testing.assert_allclose(values, host, atol=1.0e-12, rtol=0)
        diffs = [float(np.max(np.abs(v - z))) for v in (base, values, mixed)]
        print(
            f"N={len(w)} M={count} setup ms cpp/warp={build_cpu:.4f}/{build_gpu:.4f} "
            f"inverse ms cpp/host/device/mixed={t_cpu:.4f}/{t_host:.4f}/{t_gpu:.4f}/{t_mixed:.4f} "
            f"max abs error cpp/warp/mixed={diffs}",
            flush=True,
        )


def compare_series(series, points, repeats):
    """Time both evaluators on one snapshot, including rejected queries."""
    full = sc.DiskSeriesData()
    full.center = series.center
    full.constant = series.constant
    full.coefficients = series.coefficients
    full.valid = series.valid
    x = sc.as_complex(points)

    def evaluate(data):
        out = wp.empty_like(x)
        ok = wp.empty(x.size, dtype=bool)
        elapsed, _ = measure(lambda: wp.launch(_series, x.size, inputs=[data, x, out, ok]), repeats)
        return elapsed, sc.to_numpy(out), ok.numpy()

    full_time, reference, accepted = evaluate(full)
    elapsed, values, flags = evaluate(series)
    np.testing.assert_array_equal(flags, accepted)
    if not flags.any():
        raise ArithmeticError("No accepted series inverses")
    error = np.max(np.abs(values[flags] - reference[flags]))
    if not np.isfinite(error):
        raise ArithmeticError("A series inverse returned a nonfinite accepted result")
    print(
        f"M={x.size} accepted={flags.sum()} full={full_time:.3f}ms auto={elapsed:.3f}ms "
        f"max difference vs full polynomial={error:.3g}",
        flush=True,
    )


def scale(n, count, repeats, table, compare=False):
    theta = np.exp(2j * np.pi * np.arange(1, n + 1) / n)
    w = theta + 0.03 * theta**3
    batch = sc.DiskBatch([sc.as_complex(w)], order=12)

    def solve():
        return batch.solve(tol=1.0e-9, maxiter=48, block_dim=256, distributed=True)

    setup, status = measure(solve, repeats)
    if not status.numpy()[0]:
        raise ArithmeticError("Parameter solve failed")
    series = sc.DiskSeries(batch.maps[0], degree=96, initialize=False)
    prep, ready = measure(series.refresh, repeats)
    if not ready.numpy()[0]:
        raise ArithmeticError("Invalid power series")
    rng = np.random.default_rng(47)
    points = rng.uniform(-0.45, 0.45, count) + 1j * rng.uniform(-0.45, 0.45, count)
    if compare:
        print(f"N={n} solve={setup:.3f}ms series prep={prep:.3f}ms", flush=True)
        compare_series(series.data, points, repeats)
        return
    elapsed, out = queries(_series, series.data, points, repeats)
    sample = min(count, 1024)
    reference_values = wp.empty(sample, dtype=wp.vec2d)
    ok = wp.empty(sample, dtype=bool)
    wp.launch(_direct, sample, [batch.maps[0], sc.as_complex(points[:sample]), reference_values, ok])
    np.testing.assert_array_equal(ok.numpy(), True)
    truth = sc.to_numpy(reference_values)
    error = np.max(np.abs(sc.to_numpy(out[:sample]) - truth))
    print(
        f"N={n} M={count} solve={setup:.3f}ms series prep={prep:.3f}ms inverse={elapsed:.3f}ms "
        f"max difference on {sample} vs direct={error:.3g}",
        flush=True,
    )
    if table:
        build, grid = measure(lambda: sc.DiskInverseTable(batch.maps[0], 32), repeats)
        lookup, interp = queries(_lookup, grid.data, points, repeats)
        estimate = np.nanmax(np.abs(sc.to_numpy(interp[:sample]) - truth))
        print(
            f"N={n} M={count} table prep={build:.3f}ms lookup={lookup:.3f}ms max accepted difference among {sample}={estimate:.3g}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp", action="store_true", help="Compare against the separately installed C++ bindings")
    parser.add_argument("--vertices", type=int, default=128)
    parser.add_argument("--points", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--table", action="store_true")
    parser.add_argument(
        "--compare-series", action="store_true", help="Compare against full-degree polynomial evaluation"
    )
    args = parser.parse_args()
    if args.compare_series and (args.cpp or args.table):
        parser.error("--compare-series cannot be combined with --cpp or --table")
    with wp.ScopedDevice("cuda:0"):
        if args.cpp:
            reference(args.repeats, args.points)
        else:
            scale(args.vertices, args.points, args.repeats, args.table, args.compare_series)
