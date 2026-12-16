"""Check fixed-map derivatives of the three accelerated inverse paths."""

import numpy as np
import pytest
import warp as wp

import warp_sc as sc
from warp_sc.core import C, D


@wp.kernel
def _inverse_kernel(
    series: sc.DiskSeriesData, table: sc.DiskInverseData, mode: int, points: wp.array[C], values: wp.array[C]
):
    i = wp.tid()
    p = points[i]
    if mode == 0:
        estimate, _valid = sc.series_inverse(series, p, D(1e-12))
        values[i] = estimate
    elif mode == 1:
        lookup, _error, _accepted = sc.lookup_inverse(table, p, D(1))
        values[i] = lookup
    else:
        z, _ok = sc.refine_inverse(table, p)
        values[i] = z


@pytest.mark.parametrize("device", wp.get_devices())
def test_accelerated_point_gradients(device):
    """Check two real derivatives, rejected queries and masked outputs in a caller kernel."""
    mapping = sc.DiskMap(sc.Polygon([0, 1.2, 1.2 + 1j, 1j], device=device), 1e-11)
    series = sc.DiskSeries(mapping, degree=96)
    table = sc.DiskInverseTable(mapping, resolution=6)
    weights = np.array([0.37 + 0.51j, -1.1 + 0.7j, 0.3j, 0.0j])
    targets = np.array([0.51 + 0.38j, 0.64 + 0.58j, 8 + 5j, 9 + 8j])
    points = sc.as_complex(targets, device)
    points.requires_grad = True
    result = wp.empty_like(points, requires_grad=True)

    def query(mode):
        wp.launch(
            _inverse_kernel,
            points.size,
            inputs=[series.data, table.data, mode, points],
            outputs=[result],
            device=device,
        )

    for mode in range(3):
        wp.copy(points, sc.as_complex(targets, device))
        points.grad.zero_()
        with wp.Tape() as tape:
            query(mode)
        tape.backward(grads={result: sc.as_complex(weights, device)})
        actual = sc.to_numpy(points.grad).copy()
        np.testing.assert_array_equal(np.isfinite(sc.to_numpy(result)[:2]), True)
        np.testing.assert_equal(np.isnan(actual[2]), True)
        np.testing.assert_equal(actual[3], 0)
        expected = np.zeros(2, complex)
        step = 1e-6
        for direction in (1.0, 1j):
            for sign in (1, -1):
                wp.copy(points, sc.as_complex(targets + sign * direction * step, device))
                query(mode)
                value = sc.to_numpy(result)[:2]
                expected += direction * sign * np.real(value * weights[:2].conj()) / (2 * step)
        np.testing.assert_allclose(actual[:2], expected, atol=2e-7, rtol=2e-7)
