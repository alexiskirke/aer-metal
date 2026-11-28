"""M1: random and standard circuits on the GPU vs qiskit.quantum_info.Statevector."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, quantum_volume, UnitaryGate, DiagonalGate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

from aer_metal.circuit import metal_statevector
import reference as ref

FID = 1 - 1e-5


def check(qc, ref_qc=None):
    want = Statevector(qc if ref_qc is None else ref_qc).data
    got = metal_statevector(qc).data
    f = ref.fidelity(got, want)
    assert f > FID, f"fidelity {f}"
    # global phase must be right too (Statevector comparison, not just fidelity)
    np.testing.assert_allclose(got, want, atol=1e-4 * max(1, np.sqrt(len(want)) / 64))


@pytest.mark.parametrize("n", list(range(1, 17)))
def test_random_circuits(n):
    for seed in range(3):
        qc = random_circuit(n, depth=12, max_operands=min(n, 4), seed=1000 * n + seed)
        check(qc)


@pytest.mark.parametrize("n", [3, 8, 12, 16])
def test_qft(n):
    qc = QuantumCircuit(n)
    rng = np.random.default_rng(n)
    for q in range(n):
        qc.ry(rng.uniform(0, np.pi), q)
    qc.append(QFTGate(n), range(n))
    dec = qc.decompose()
    check(dec)                # QFT as cp/h/swap
    check(qc, ref_qc=dec)     # QFT as one big gate -> definition (ref via decomposition)


@pytest.mark.parametrize("n", [4, 7, 10, 14])
def test_quantum_volume(n):
    check(quantum_volume(n, seed=n))
    check(quantum_volume(n, seed=n).decompose())


@pytest.mark.parametrize("n", [6, 12])
def test_dense_and_diagonal_gates(n):
    rng = np.random.default_rng(7 * n)
    qc = QuantumCircuit(n)
    for k in [k for k in (1, 2, 3, 5, 6, 7) if k <= n]:
        qs = [int(q) for q in rng.permutation(n)[:k]]
        qc.append(UnitaryGate(ref.random_unitary(1 << k, rng)), qs)
        qs = [int(q) for q in rng.permutation(n)[:k]]
        qc.append(DiagonalGate(list(np.exp(1j * rng.uniform(0, 6.3, 1 << k)))), qs)
    qc.mcx([0, 1, 2], 3)
    qc.mcx([4, 5], 0, ctrl_state="01")
    qc.mcp(0.7, [1, 3], 5)
    qc.cswap(2, 4, 5)
    qc.append(UnitaryGate(ref.random_unitary(4, rng)).control(2, ctrl_state=2), [0, 1, 2, 3])
    check(qc)


def test_initialize_full():
    rng = np.random.default_rng(3)
    n = 9
    v = ref.random_state(1 << n, rng)
    qc = QuantumCircuit(n)
    qc.h(0)
    qc.initialize(v, list(range(n)))
    qc.cx(0, 3)
    got = metal_statevector(qc).data
    want = Statevector(v).evolve(QuantumCircuit(n).compose(qc.data[-1].operation.definition
                                                            if False else _cx(n, 0, 3))).data
    assert ref.fidelity(got, want) > FID
    # permuted qubit order
    perm = list(rng.permutation(n))
    qc = QuantumCircuit(n)
    qc.initialize(v, perm)
    want = Statevector(QuantumCircuit(n).compose(_sp(v, n), qubits=perm)).data
    assert ref.fidelity(metal_statevector(qc).data, want) > FID


def _cx(n, c, t):
    qc = QuantumCircuit(n)
    qc.cx(c, t)
    return qc


def _sp(v, n):
    from qiskit.circuit.library import StatePreparation
    qc = QuantumCircuit(n)
    qc.append(StatePreparation(v), range(n))
    return qc
