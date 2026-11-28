"""sample_sorted: GPU chunk sums + host scan of the chunks that receive samples."""
import numpy as np
import pytest
from qiskit import QuantumCircuit

from aer_metal import MetalSimulator
from aer_metal.statevector import MetalStateVector


@pytest.mark.parametrize("n", [10, 16, 19])
def test_sample_sorted_matches_cdf(n):
    rng = np.random.default_rng(n)
    psi = (rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)).astype(np.complex64)
    psi /= np.linalg.norm(psi)
    sv = MetalStateVector(n, psi)
    rnds = np.sort(rng.random(5000))
    got = np.asarray(sv._sv.sample_sorted(rnds.tolist()))
    p = np.abs(psi.astype(np.complex128)) ** 2
    want = np.searchsorted(np.cumsum(p), rnds, side="right")
    # boundaries can move by float rounding of the chunk sums: allow rare
    # off-by-one-index disagreements only
    diff = got != want
    assert diff.mean() < 1e-3
    assert np.all(np.abs(got[diff].astype(np.int64) - want[diff]) <= 1)


def test_sample_sorted_sparse_state_edges():
    """Support only in the first and last amplitude and in one middle chunk."""
    n = 18
    psi = np.zeros(1 << n, dtype=np.complex64)
    psi[0] = np.sqrt(0.25)
    psi[(1 << n) - 1] = np.sqrt(0.25)
    psi[5 * 4096 + 17] = np.sqrt(0.5)
    sv = MetalStateVector(n, psi)
    rnds = sorted(np.random.default_rng(1).random(4000).tolist() + [0.0, 0.999999999])
    got = sv._sv.sample_sorted(rnds)
    assert set(got) <= {0, (1 << n) - 1, 5 * 4096 + 17}
    vals, cnt = np.unique(got, return_counts=True)
    frac = dict(zip(vals.tolist(), (cnt / len(got)).tolist()))
    assert abs(frac[5 * 4096 + 17] - 0.5) < 0.03
    assert got[-1] == (1 << n) - 1 and got[0] == 0


def test_measure_all_spread_over_chunks():
    """Backend path (> 20 measured qubits -> sample_sorted): 16 equiprobable outcomes
    spread over low and high qubits."""
    n = 22
    qc = QuantumCircuit(n)
    for q in (0, 1, 20, 21):
        qc.h(q)
    qc.cx(21, 10)
    qc.measure_all()
    shots = 16000
    counts = MetalSimulator().run(qc, shots=shots, seed_simulator=3).result().get_counts()
    assert len(counts) == 16
    for k, v in counts.items():
        assert k[n - 1 - 10] == k[0]  # qubit 10 copies qubit 21 (bitstring is big-endian)
        assert abs(v / shots - 1 / 16) < 0.012
