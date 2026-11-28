"""M2 core additions: Pauli expval, sampling, copy, view."""
import numpy as np
import pytest
from qiskit.quantum_info import Pauli, Statevector, random_statevector

from aer_metal import MetalStateVector


@pytest.mark.parametrize("n", [1, 3, 7, 12])
def test_expval_pauli_random(n):
    rng = np.random.default_rng(n)
    psi = random_statevector(2**n, seed=n)
    sv = MetalStateVector(n, psi.data)
    for _ in range(20):
        label = "".join(rng.choice(list("IXYZ"), size=n))
        ref = np.real(psi.expectation_value(Pauli(label)))
        got = sv.expval_pauli_label(label)
        assert abs(got - ref) < 2e-5, (label, got, ref)


def test_expval_subset_qubits():
    psi = random_statevector(2**5, seed=3)
    sv = MetalStateVector(5, psi.data)
    ref = np.real(psi.expectation_value(Pauli("XY"), [4, 1]))
    assert abs(sv.expval_pauli_label("XY", [4, 1]) - ref) < 2e-5


def test_sampling_distribution():
    n = 6
    psi = random_statevector(2**n, seed=11)
    sv = MetalStateVector(n, psi.data)
    rng = np.random.default_rng(0)
    shots = 200000
    idx = sv.sample_indices(rng, shots)
    counts = np.bincount(idx.astype(np.int64), minlength=2**n) / shots
    p = np.abs(psi.data) ** 2
    assert 0.5 * np.abs(counts - p).sum() < 0.01


def test_sampling_zero_tail():
    sv = MetalStateVector(4)
    sv.apply_matrix([0], np.array([[1, 1], [1, -1]]) / np.sqrt(2))
    idx = sv.sample_indices(np.random.default_rng(1), 1000)
    assert set(idx.tolist()) <= {0, 1}


def test_copy_and_view():
    psi = random_statevector(2**8, seed=5)
    a = MetalStateVector(8, psi.data)
    b = MetalStateVector(8)
    b.copy_from(a)
    a.apply_mcx([], 0)
    np.testing.assert_allclose(b.to_numpy(), psi.data, atol=1e-6)
    v = b.view()
    np.testing.assert_allclose(v, psi.data, atol=1e-6)
