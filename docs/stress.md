# Nonconvex disk maps near the boundary

The [stress script](../benchmarks/stress.py) checks the full FP64 solve and [direct per-point inverse](disk_inverses.md#direct-inversion) on nonconvex polygons. It records convergence flags and round-trip errors. The series and lookup table require convex polygons and play no part in this test. For timings on a different workload, see the [convex series benchmark](../benchmarks/README.md#large-disk-problems).

```sh
uv run python benchmarks/stress.py
uv run python benchmarks/stress.py --vertices 1000
uv run python benchmarks/stress.py --vertices 10000 --target moderate
uv run python benchmarks/stress.py --vertices 10000 --target deep
```

The default uses 128 vertices on the first CUDA device. Add `--device cpu` for a CPU check. The large examples are deliberately separate. Direct inversion evaluates the Schwarz–Christoffel product over every vertex many times per query, even for a small point set.

## Inputs and checks

Sample equally spaced complex numbers `t` on the unit circle, ending at 1. The targets are polygons through `t + a*t**5`. The moderate target uses `a = 0.08`, the deep target `a = 0.19`. Both have four inward bends. Near each bend the limiting smooth map has minimum boundary derivative magnitude `1 - 5*a`, respectively 0.6 and 0.05. Increasing the amplitude makes the inverse more sensitive.

Each case uses the distributed `DiskBatch` solve at quadrature order 12, side-ratio tolerance `1e-9`, 64 iterations at most and 256 lanes per tile. A user kernel computes `w = forward_map(mapping, z)`, calls `back, ok = inverse_map(mapping, w)` and checks the image of each accepted preimage. The workload uses 64 points at each of three radii. Two directions point at the prevertices with the largest and smallest turning exponents. The remaining directions come from a uniform angular sample using NumPy seed 47.

The script requires every moderate and deep query to converge and rejects nonfinite accepted values or errors exceeding `1e-7`. Results below report maximum absolute errors over accepted points. The disk error is `|back - z|`. The polygon error is `|forward_map(mapping, back) - w|`. These are consistency checks on the computed polygon map. They do not measure the accuracy of that map against an independent solution.

## CUDA results

Warp 1.20.1 ran on an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb slice. All four parameter solves converged. All 64 queries in each row succeeded.

| Vertices | Target | Reflex vertices | 1 − radius | Max disk error | Max polygon error |
|---:|---|---:|---:|---:|---:|
| 1,000 | Moderate | 228 | 1e-2 | 1.14e-16 | 1.11e-16 |
| 1,000 | Moderate | 228 | 1e-6 | 1.57e-16 | 1.24e-16 |
| 1,000 | Moderate | 228 | 1e-10 | 1.57e-16 | 2.29e-16 |
| 1,000 | Deep | 84 | 1e-2 | 4.00e-16 | 1.57e-16 |
| 1,000 | Deep | 84 | 1e-6 | 4.84e-15 | 2.22e-16 |
| 1,000 | Deep | 84 | 1e-10 | 6.14e-14 | 3.14e-16 |
| 10,000 | Moderate | 2,300 | 1e-2 | 2.48e-16 | 1.57e-16 |
| 10,000 | Moderate | 2,300 | 1e-6 | 1.57e-16 | 1.24e-16 |
| 10,000 | Moderate | 2,300 | 1e-10 | 1.57e-16 | 2.22e-16 |
| 10,000 | Deep | 820 | 1e-2 | 4.44e-16 | 2.48e-16 |
| 10,000 | Deep | 820 | 1e-6 | 6.75e-16 | 1.57e-16 |
| 10,000 | Deep | 820 | 1e-10 | 1.11e-15 | 1.11e-16 |

## Limits

The 128-vertex default also passed all 384 queries. Its largest disk error was `1e-10` on the deep target at the smallest radial gap, despite a polygon error of only `1.11e-16` at that radius. Near a reflex corner, even a tiny image residual can correspond to a larger preimage error.

To exercise a failed solve, run `uv run python benchmarks/stress.py --target crowded`. The 128 vertices follow the radial curve `t * (1 + 0.9*real(t**5))`, producing five long lobes separated by narrow necks. On the same GPU the solver returned false within the same 64-step budget. The script checked that the multiplier was NaN and skipped the inverse launch. This optional case permits reported failures, so it can also display convergence if a different resolution or solver improves the result.
