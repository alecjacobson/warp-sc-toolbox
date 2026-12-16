"""Exercise batched cross-ratio solves through changing triangulations."""

import numpy as np
import pytest
import warp as wp

import warp_sc as sc
from tests.golden import cases
from warp_sc.core import C, D


@wp.kernel(enable_backward=False)
def _query_kernel(m: sc.CrDiskData, z: wp.array[C], w: wp.array[C], back: wp.array[C]):
    i = wp.tid()
    w[i] = sc.crmap(m, z[i])
    back[i] = sc.crinvmap(m, w[i])


@wp.kernel(enable_backward=False)
def _fused_kernel(work: wp.array[sc.CrDiskWork], values: wp.array[C]):
    instance, lane = wp.tid()
    state = work[instance]
    if sc.tile_solve_crdisk(state, lane, D(1e-10), 100):
        if lane == 0:
            values[instance] = sc.crmap(state.parameters.data, C())
    elif lane == 0:
        values[instance] = C(D(wp.nan))


@pytest.mark.parametrize("device", wp.get_devices())
def test_crbatch_goldens(device):
    """Match the MATLAB chart order and interior evaluations in both directions."""
    gold = list(cases("crdiskmap_class", "cases_eval"))
    vertices = [sc.as_complex(row[0]["w"], device) for row in gold]
    batch = sc.CrDiskBatch(vertices, order=12)
    np.testing.assert_array_equal(batch.solve(tol=1e-12).numpy(), True)
    for m, (inputs, expected, tol, desc) in zip(batch.maps, gold, strict=True):
        np.testing.assert_array_equal(m.quads.numpy(), inputs["Qqlvert"].reshape(4, -1).T - 1)
        points = sc.as_complex(inputs["zp"], device)
        values = wp.empty_like(points)
        back = wp.empty_like(points)
        wp.launch(_query_kernel, points.size, inputs=[m, points, values, back], device=device)
        np.testing.assert_allclose(sc.to_numpy(values), expected["wp"], atol=tol, rtol=0, err_msg=desc)
        interior = np.abs(inputs["zp"]) < 0.95
        np.testing.assert_allclose(sc.to_numpy(back)[interior], inputs["zp"][interior], atol=1e-7, rtol=0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_crbatch_replay(device):
    """Refresh state after failures, changing chart connectivity without reallocating."""
    n = 6
    regular = np.exp(2j * np.pi * np.arange(n) / n)
    elbow = np.array([1j, -1 + 1j, -1 - 1j, 1 - 1j, 1, 0])
    source = sc.as_complex(elbow, device)
    channel = sc.as_complex([4, 2j, -2 + 4j, -3, -3 - 1j, 2 - 2j], device)
    batch = sc.CrDiskBatch([source, channel], order=10)
    np.testing.assert_array_equal(batch.solve(maxiter=1).numpy(), [False, False])
    np.testing.assert_equal(batch.workspace[0].status.numpy()[0], sc.CrDiskStatus.ITERATION_LIMIT)
    np.testing.assert_equal(batch.workspace[1].status.numpy()[0], sc.CrDiskStatus.NARROW_CHANNEL)

    batch = sc.CrDiskBatch([source], order=10, split_sizes=[n])
    values = wp.empty(1, dtype=C, device=device)

    def run():
        wp.launch_tiled(_fused_kernel, dim=1, inputs=[batch.work, values], block_dim=128, device=device)

    run()
    if device.is_cuda:
        with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
            run()
    acute = regular.copy()
    acute[0] = 8
    for w, status in [
        (regular, sc.CrDiskStatus.SUCCESS),
        (regular[::-1], sc.CrDiskStatus.INVALID),
        (acute, sc.CrDiskStatus.SPLIT_SIZE),
        (elbow, sc.CrDiskStatus.SUCCESS),
        (2 * regular + 1j, sc.CrDiskStatus.SUCCESS),
    ]:
        wp.copy(source, sc.as_complex(w, device))
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            run()
        np.testing.assert_equal(batch.workspace[0].status.numpy()[0], status)
        if status == sc.CrDiskStatus.SUCCESS:
            ref = sc.CrDiskMap(sc.Polygon(w, device=device), tol=1e-10)
            np.testing.assert_allclose(sc.to_numpy(values), ref.eval([0]), atol=1e-7, rtol=0)
        else:
            np.testing.assert_array_equal(np.isnan(sc.to_numpy(values)), True)
            np.testing.assert_array_equal(np.isnan(sc.to_numpy(batch.maps[0].aff)[:, 0]), True)


def test_crbatch_validation():
    """Require a feasible split count and at least one internal diagonal."""
    square = sc.as_complex([0, 1, 1 + 1j, 1j], "cpu")
    with pytest.raises(ValueError, match="two vertices"):
        sc.CrDiskBatch([square], split_sizes=[5])
    with pytest.raises(ValueError, match="four vertices"):
        sc.CrDiskBatch([square[:3]])
