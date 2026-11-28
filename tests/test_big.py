"""Opt-in (AER_METAL_BIG=1): dispatches with > 2^30 threads use a 2-D grid."""
import os

import numpy as np
import pytest

from aer_metal import MetalStateVector
import reference as ref

pytestmark = pytest.mark.skipif(os.environ.get("AER_METAL_BIG") != "1",
                                reason="set AER_METAL_BIG=1 (allocates 16 GB)")


def test_31_qubits_2d_grid():
    n = 31
    sv = MetalStateVector(n)  # set_basis: 2^31 threads
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    sv.apply_matrix([30], H)          # 2^30 groups
    sv.apply_matrix([0], H)
    sv.apply_diagonal([30], [1, 1j])  # 2^31 threads
    rng = np.random.default_rng(0)
    U = ref.random_unitary(64, rng)
    sv.apply_matrix([1, 2, 3, 4, 5, 6], U)  # mat_cached, 2^31 threads
    sv.apply_mcx([30], 29)
    assert abs(sv.norm() - 1) < 1e-4
    p = sv.probabilities([0, 30, 29])
    # qubit0: 50/50; qubit30 50/50; qubit29 == qubit30 after the cx
    want = np.array([0.25, 0.25, 0, 0, 0, 0, 0.25, 0.25])
    np.testing.assert_allclose(p, want, atol=1e-5)
    a = sv._sv.get_state()
    col = U[:, 0]
    # amplitude of |q30=1,q29=1, q1..6 = j, q0=b>: (1/2) * 1j * col[j]
    for j in (0, 5, 63):
        for b in (0, 1):
            idx = (1 << 30) | (1 << 29) | (j << 1) | b
            assert abs(a[idx] - 0.5 * 1j * col[j]) < 1e-5


@pytest.mark.parametrize("check", ["ghz", "qft", "prod", "dyn"])
def test_big_analytic(check):
    """Full backend path at AER_METAL_BIG_N qubits (default 31) vs analytic answers."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import big_check

    n = int(os.environ.get("AER_METAL_BIG_N", "31"))
    assert big_check.CHECKS[check](n, np.random.default_rng(1000 + n))
