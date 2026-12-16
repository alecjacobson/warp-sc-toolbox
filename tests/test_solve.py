import numpy as np
import pytest
import warp as wp
from warp_sc.solve import solve
from warp_sc.core import D


@wp.struct
class System:
    k: D


@wp.func
def quadratic(s: System, x: wp.array[D], out: wp.array[D]):
    out[0] = x[1] * x[1] - s.k
    out[1] = x[0] * x[0] - D(1.0)


@pytest.mark.parametrize("device", wp.get_devices())
def test_pivot(device):
    """Solve a permuted system and report a singular Jacobian."""
    s = System()
    s.k = 4.0
    x = wp.array([0.2, 0.7], dtype=D, device=device)
    solve(quadratic, s, x)
    np.testing.assert_allclose(x.numpy(), [1, 2], rtol=0, atol=1.0e-11)
    s.k = -1.0
    with pytest.raises(ArithmeticError):
        solve(quadratic, s, x)
