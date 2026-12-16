"""Time native C++ rectangle inversion using the Warp hourglass solution."""

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np


def main():
    """Warm up, time one full inverse batch, check its reprojection and save the reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Solved NPZ from hourglass.py --save-map")
    parser.add_argument("output", type=Path, help="Reference NPZ for hourglass.py --cpp-reference")
    parser.add_argument("--library", type=Path, required=True, help="Path to the compiled runner library")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")

    corners = np.array([1, 26, 51, 76])
    with np.load(args.input, allow_pickle=False) as data:
        w = np.ascontiguousarray(data["w"], dtype=np.complex128)
        beta = np.ascontiguousarray(data["beta"], dtype=np.float64)
        prevertices = np.ascontiguousarray(data["z"], dtype=np.complex128)
        c = np.ascontiguousarray(data["constant"], dtype=np.complex128)
        length = float(data["strip_length"].item())
        q = np.asfortranarray(data["qdat"], dtype=np.float64)
        queries = np.ascontiguousarray(data["points"], dtype=np.complex128)
        if "corners" in data:
            corners = data["corners"]
            if corners.shape != (4,) or corners.dtype.kind not in "iu" or np.any((corners < 1) | (corners > 100)):
                raise ValueError("Expected four one-based corner indices")

    if w.shape != (100,) or beta.shape != w.shape or prevertices.shape != w.shape:
        raise ValueError("Expected the 100-vertex hourglass")
    if q.ndim != 2 or q.shape[0] < 1 or q.shape[1] != 2 * (w.size + 1):
        raise ValueError("Invalid quadrature dimensions")
    if queries.ndim != 1 or not 0 < queries.size < 2**30:
        raise ValueError("Expected a vector of fewer than 2^30 queries")
    if c.shape != (1,) or c[0] == 0 or length <= 0 or not np.isfinite(length):
        raise ValueError("Invalid rectangle constant or strip length")
    if not all(np.isfinite(a).all() for a in (w, beta, prevertices, c, q, queries)):
        raise ValueError("Expected finite parameters and queries")
    # Upstream rcorners infers the four corners from coordinate extrema.
    k, kp = prevertices.real.max(), prevertices.imag.max()
    if k <= 0 or kp <= 0 or prevertices.real.min() != -k or prevertices.imag.min() != 0:
        raise ValueError("Expected rectangle bounds [-K, K] and [0, Kp]")
    expected = [k, k + 1j * kp, -k + 1j * kp, -k]
    np.testing.assert_array_equal(prevertices[corners - 1], expected)

    vector = np.ctypeslib.ndpointer(np.complex128, ndim=1, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    matrix = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="F_CONTIGUOUS")
    flags = np.ctypeslib.ndpointer(np.intc, ndim=1, flags="C_CONTIGUOUS")
    call = ct.CDLL(str(args.library.resolve())).rectangle_query
    map_types = [ct.c_int, vector, real, vector, vector, ct.c_double, ct.c_int, matrix]
    call.argtypes = [*map_types, ct.c_int, vector, vector, flags, real, ct.c_bool]
    call.restype = ct.c_int

    def invoke(points, inverse):
        result = np.empty_like(points)
        failed = np.zeros(points.size, dtype=np.intc)
        times = np.zeros(2)
        count = call(
            w.size, w, beta, prevertices, c, length, len(q), q, len(points), points, result, failed, times, inverse
        )
        if count < 0 or count != failed.sum():
            raise RuntimeError("The native call failed or returned inconsistent failure flags")
        if count or not np.isfinite(result).all():
            raise ArithmeticError(
                f"Native call flagged {count} failures and returned {(~np.isfinite(result)).sum()} nonfinite points "
                f"(inverse={inverse}, wall_s={times[0]:.6f}, cpu_s={times[1]:.6f})"
            )
        return result, failed.astype(bool), times

    warm, _, _ = invoke(queries[:32], True)
    invoke(warm, False)
    z, failed, (wall, cpu) = invoke(queries, True)
    print(f"rinvmap count={len(z)} failures={failed.sum()} wall_s={wall:.6f} cpu_s={cpu:.6f}", flush=True)
    back, _, _ = invoke(z, False)
    residual = np.abs(back - queries)
    median, p99, maximum = np.percentile(residual, [50, 99, 100])
    print(f"rmap residual_median={median:.3g} residual_p99={p99:.3g} residual_max={maximum:.3g}")
    if maximum > 1e-7:
        raise ArithmeticError("Native reprojection error exceeds 1e-7")
    np.savez(
        args.output,
        vertices=w,
        queries=queries,
        corners=corners,
        z=z,
        failed=failed,
        residual=residual,
        wall_s=wall,
        cpu_s=cpu,
    )


if __name__ == "__main__":
    main()
