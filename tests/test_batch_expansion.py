"""Compare the disk edge expansion with direct nodewise logarithmic sums."""

import numpy as np
import pytest
import warp as wp

from warp_sc.batch_expansion import GROUP, GROUP_THRESHOLD, tile_edge_nodes, tile_group_moments
from warp_sc.batch_node import tile_node
from warp_sc.canonical import MapData, _arc_midpoint
from warp_sc.core import D, as_complex, scqdata


@wp.kernel(enable_backward=False)
def _groups_kernel(m: MapData, groups: wp.array[D]):
    block, lane = wp.tid()
    tile_group_moments(m, block * GROUP, lane, groups)


@wp.kernel(enable_backward=False)
def _edge_kernel(m: MapData, edges: wp.array[int], values: wp.array2d[D], expanded: wp.array[int], groups: wp.array[D]):
    t, lane = wp.tid()
    i = edges[t]
    j = (i + 1) % m.z.shape[0]
    mid = _arc_midpoint(m.z[i], m.z[j])
    used = tile_edge_nodes(m, i, j, mid, lane, values, groups)
    votes = wp.tile_sum(wp.tile(int(used)))[0]
    if lane == 0:
        expanded[i] = wp.where(votes == 0, 0, wp.where(votes == wp.block_dim(), 1, -1))


@wp.kernel(enable_backward=False)
def _direct_kernel(m: MapData, edges: wp.array[int], values: wp.array2d[D]):
    t, q, lane = wp.tid()
    i = edges[t]
    j = (i + 1) % m.z.shape[0]
    mid = _arc_midpoint(m.z[i], m.z[j])
    first = tile_node(m, i, j, mid, q, lane)
    second = tile_node(m, j, i, mid, q, lane)
    if lane == 0:
        values[q, i] = first + second


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("block_dim", [32, 128])
def test_edge_expansion(device, block_dim):
    """Check signed, nonuniform data and switch paths at the cyclic seam during graph replay."""
    n = 317
    order = 11
    theta = np.arange(n) * (2 * np.pi / n)
    gaps = 1 + 0.27 * np.cos(theta) + 0.11 * np.sin(3 * theta)
    gaps[[-1, n // 2]] *= 0.5
    gaps *= 2 * np.pi / gaps.sum()
    angles = np.concatenate(([0], np.cumsum(gaps[:-1]))) + 0.5 * gaps[-1]
    ordinary = np.exp(1j * angles)
    # Break rotational and reflection symmetry so that missing odd moments
    # cannot cancel between the two half-arcs of an edge.
    beta = np.random.default_rng(95).uniform(-0.09, 0.09, n)
    beta -= beta.mean() + 2 / n
    m = MapData()
    m.w = as_complex(ordinary, device)
    m.z = wp.clone(m.w)
    m.beta = wp.array(beta, dtype=D, device=device)
    m.q = scqdata(beta, order, device)
    result = wp.empty((order, n), dtype=D, device=device)
    reference = wp.empty_like(result)
    expanded = wp.empty(n, dtype=int, device=device)
    edges = wp.array(np.arange(n), dtype=int, device=device)
    groups = wp.empty(0, dtype=D, device=device)

    def launch():
        wp.launch_tiled(
            _edge_kernel, dim=n, inputs=[m, edges, result, expanded, groups], block_dim=block_dim, device=device
        )

    launch()
    if device.is_cuda:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            launch()

    # The last edge crosses the index seam. Crowd each of its endpoints
    # independently, then both. Restore expansion with different gaps.
    for left, right, scale in [
        (False, False, 1),
        (True, False, 1),
        (False, True, 1),
        (True, True, 1),
        (False, False, 0.6),
    ]:
        z = ordinary.copy()
        z[-1] = np.exp(-0.5j * gaps[-1] * scale)
        if left:
            z[-2] = z[-1] * np.exp(-1e-5j)
        if right:
            z[1] = z[0] * np.exp(1e-5j)
        wp.copy(m.z, as_complex(z, device))
        result.fill_(np.nan)
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            launch()
        wp.launch_tiled(
            _direct_kernel, dim=(n, order), inputs=[m, edges, reference], block_dim=block_dim, device=device
        )
        flags = expanded.numpy()
        np.testing.assert_array_equal(flags >= 0, True)
        np.testing.assert_equal(flags[-1], int(not (left or right)))
        np.testing.assert_equal(flags[n // 2], 1)
        actual = result.numpy()
        np.testing.assert_array_equal(np.isfinite(actual), True)
        np.testing.assert_allclose(actual, reference.numpy(), rtol=5e-13, atol=0)
        if left and right:
            # Both adaptive half-arcs place their entire integral in row zero.
            np.testing.assert_array_equal(actual[1:, -1], 0)
            np.testing.assert_array_less(0, actual[0, -1])
        else:
            np.testing.assert_array_less(0, actual[:, -1])


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("n", [5, 257], ids=["small", "wide-arc"])
def test_direct_ordinary_edge(device, n):
    """Keep every row on a nonsubdivided edge when the far expansion is unavailable."""
    order = 8
    m = MapData()
    gaps = np.full(n, 2 * np.pi / n)
    if n > 5:
        # Make edge 1 too wide for far-field separation, but leave enough
        # space at both endpoints to use the ordinary one-panel rule.
        gaps[:3] = [0.4, 1.0, 0.4]
        gaps[3:] = (2 * np.pi - gaps[:3].sum()) / (n - 3)
    m.z = as_complex(np.exp(1j * np.concatenate(([0], np.cumsum(gaps[:-1])))), device)
    m.w = m.z
    beta = np.full(n, -2 / n)
    m.beta = wp.array(beta, dtype=D, device=device)
    m.q = scqdata(beta, order, device)
    result = wp.empty((order, n), dtype=D, device=device)
    reference = wp.empty_like(result)
    expanded = wp.empty(n, dtype=int, device=device)
    edges = wp.array([1], dtype=int, device=device)
    groups = wp.empty(0, dtype=D, device=device)
    wp.launch_tiled(_edge_kernel, dim=1, inputs=[m, edges, result, expanded, groups], block_dim=32, device=device)
    wp.launch_tiled(_direct_kernel, dim=(1, order), inputs=[m, edges, reference], block_dim=32, device=device)
    np.testing.assert_equal(expanded.numpy()[1], 0)
    np.testing.assert_array_less(0, result.numpy()[:, 1])
    np.testing.assert_allclose(result.numpy()[:, 1], reference.numpy()[:, 1], rtol=5e-14, atol=0)


@pytest.mark.parametrize("device", wp.get_devices())
@pytest.mark.parametrize("tail", [0, GROUP - 2], ids=["full", "partial"])
def test_group_expansion(device, tail):
    """Verify shared moments, per-edge fallback and direct sums across the cyclic seam."""
    full = (GROUP_THRESHOLD + GROUP - 1) // GROUP * GROUP
    n = full + tail
    order = 9
    # A wide edge defeats both expansions. Its group still has ordinary
    # edges that can use their own moments without sharing distant sources.
    rejected = (full // (2 * GROUP)) * GROUP
    wide = rejected + GROUP // 2
    gaps = 1 + 0.025 * np.sin(np.arange(n) * (6 * np.pi / n))
    gaps[wide] *= 8
    gaps *= 2 * np.pi / gaps.sum()
    angles = np.concatenate(([0], np.cumsum(gaps[:-1]))) + 0.5 * gaps[-1]
    beta = np.random.default_rng(82).uniform(-0.04, 0.04, n)
    beta -= beta.mean() + 2 / n
    m = MapData()
    m.z = as_complex(np.exp(1j * angles), device)
    m.w = m.z
    m.beta = wp.array(beta, dtype=D, device=device)
    m.q = scqdata(beta, order, device)

    indices = np.unique([0, GROUP - 1, GROUP, rejected, wide, rejected + GROUP - 1, full - GROUP, full - 1, n - 1])
    edges = wp.array(indices, dtype=int, device=device)
    result = wp.empty((order, n), dtype=D, device=device)
    reference = wp.empty_like(result)
    expanded = wp.empty(n, dtype=int, device=device)
    # Seed positive dummy radii to expose accidental reuse for a partial group.
    groups = wp.full(n + GROUP, 1.0, dtype=D, device=device)
    wp.launch_tiled(_groups_kernel, dim=n // GROUP, inputs=[m, groups], block_dim=128, device=device)
    moments = groups.numpy().copy()
    np.testing.assert_array_less(0, moments[[0, GROUP, full - GROUP]])
    np.testing.assert_equal(moments[rejected], 0)
    wp.launch_tiled(
        _direct_kernel, dim=(len(indices), order), inputs=[m, edges, reference], block_dim=32, device=device
    )
    expected = reference.numpy()[:, indices]
    np.testing.assert_array_equal(np.isfinite(expected), True)

    # Increase every group log constant by log(2) on a second launch. Only
    # edges that actually read shared coefficients should double in value.
    starts = indices // GROUP * GROUP
    shared = (starts != rejected) & (starts < full)
    for factor in (1, 2):
        if factor == 2:
            moments[1::GROUP] += np.log(2)
            wp.copy(groups, wp.array(moments, dtype=D, device=device))
        result.fill_(np.nan)
        wp.launch_tiled(
            _edge_kernel, dim=len(indices), inputs=[m, edges, result, expanded, groups], block_dim=32, device=device
        )
        np.testing.assert_array_equal(expanded.numpy()[indices], indices != wide)
        np.testing.assert_allclose(
            result.numpy()[:, indices], expected * np.where(shared, factor, 1), rtol=5e-13, atol=0
        )
