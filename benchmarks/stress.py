"""Check large nonconvex disk maps and near-boundary FP64 inverses without timing."""

import argparse

import numpy as np
import warp as wp

import warp_sc as sc

_GAPS = (1e-2, 1e-6, 1e-10)


@wp.kernel(enable_backward=False)
def _roundtrip_kernel(
    mapping: sc.MapData,
    z: wp.array[wp.vec2d],
    targets: wp.array[wp.vec2d],
    preimages: wp.array[wp.vec2d],
    images: wp.array[wp.vec2d],
    status: wp.array[bool],
):
    i = wp.tid()
    target = sc.forward_map(mapping, z[i])
    x, success = sc.inverse_map(mapping, target)
    targets[i] = target
    preimages[i] = x
    status[i] = success
    if success:
        images[i] = sc.forward_map(mapping, x)
    else:
        images[i] = wp.vec2d(wp.float64(wp.nan), wp.float64(wp.nan))


def exercise(vertices, name, samples, *, require_success):
    """Solve one target and report all failures alongside accepted round-trip errors."""
    batch = sc.DiskBatch([sc.as_complex(vertices)], order=12)
    solved = bool(batch.solve(tol=1e-9, maxiter=64, block_dim=256, distributed=True).numpy()[0])
    mapping = batch.maps[0]
    reflex = np.count_nonzero(mapping.beta.numpy() > 0)
    if not reflex:
        raise ValueError("A stress target must be nonconvex")
    print(f"N={len(vertices)} {name} reflex={reflex} solved={solved}", flush=True)
    if not solved:
        np.testing.assert_array_equal(np.isnan(sc.to_numpy(mapping.c)), True)
        if require_success:
            raise ArithmeticError("Expected this parameter solve to converge")
        print("  No queries issued for a failed solve", flush=True)
        return
    angles = np.random.default_rng(47).uniform(0, 2 * np.pi, samples)
    # Include radial approaches to the most concave and most convex corners.
    beta = mapping.beta.numpy()
    prevertices = sc.to_numpy(mapping.z)
    directions = np.exp(1j * angles)
    directions[:2] = prevertices[[beta.argmax(), beta.argmin()]]
    expected = (1 - np.array(_GAPS)[:, None]) * directions
    z = sc.as_complex(expected)
    targets, preimages, images = [wp.empty_like(z) for _ in range(3)]
    status = wp.empty(z.size, dtype=bool)
    wp.launch(_roundtrip_kernel, z.size, inputs=[mapping, z, targets, preimages, images, status])
    valid = status.numpy().reshape(expected.shape)
    w = sc.to_numpy(targets).reshape(expected.shape)
    back = sc.to_numpy(preimages).reshape(expected.shape)
    check = sc.to_numpy(images).reshape(expected.shape)
    np.testing.assert_array_equal(np.isfinite(w), True)
    np.testing.assert_array_equal(np.isfinite(back), valid)
    np.testing.assert_array_equal(np.isfinite(check), valid)
    for i, gap in enumerate(_GAPS):
        mask = valid[i]
        line = f"  1-r={gap:.0e} accepted={mask.sum()}/{samples}"
        if mask.any():
            dz = np.max(np.abs(back[i, mask] - expected[i, mask]))
            dw = np.max(np.abs(check[i, mask] - w[i, mask]))
            line += f" max|Δz|={dz:.3g} max|Δw|={dw:.3g}"
            if dz > 1e-7 or dw > 1e-7:
                raise ArithmeticError(f"Accepted round trip exceeds 1e-7: {line}")
        print(line, flush=True)
    if require_success:
        np.testing.assert_array_equal(valid, True)


def main():
    """Run nonconvex targets at each requested resolution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vertices", type=int, nargs="+", default=[128])
    parser.add_argument("--samples", type=int, default=64, help="Points at each radial gap")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--target", nargs="+", choices=("moderate", "deep", "crowded"), default=["moderate", "deep"])
    args = parser.parse_args()
    if min(args.vertices) < 32 or args.samples < 2:
        parser.error("Use at least 32 vertices and two samples per radius")
    with wp.ScopedDevice(args.device):
        for n in args.vertices:
            t = np.exp(2j * np.pi * np.arange(1, n + 1) / n)
            for target, amplitude in (("moderate", 0.08), ("deep", 0.19)):
                if target in args.target:
                    exercise(t + amplitude * t**5, target, args.samples, require_success=True)
            if "crowded" in args.target:
                exercise(t * (1 + 0.9 * (t**5).real), "crowded", args.samples, require_success=False)


if __name__ == "__main__":
    main()
