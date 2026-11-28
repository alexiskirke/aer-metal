"""Fusion (port of Aer's Transpile::Fusion) and large-n backend paths."""
import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, quantum_volume
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

import qiskit_aer  # noqa: F401
from qiskit_aer import AerSimulator

from aer_metal import MetalSimulator, MetalStateVector
from aer_metal.fusion import FusionConfig, fuse_circuit, fuse_ops
from aer_metal.lowering import Lowerer
from aer_metal.ops import apply_op


def _fid(a, b):
    return abs(np.vdot(a, b)) ** 2


def _run_ops(n, ops):
    sv = MetalStateVector(n)
    for op in ops:
        apply_op(sv, op)
    return sv.to_numpy().astype(np.complex128)


@pytest.mark.parametrize("max_q", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(3))
def test_fusion_random_small_forced(seed, max_q):
    """Force fusion on small circuits (threshold 0) so we can compare exactly."""
    n = 8
    qc = random_circuit(n, 14, max_operands=3, seed=seed)
    cfg = FusionConfig(enable=True, threshold=0, max_qubit=max_q)
    raw = Lowerer(n).lower(qc)
    fused = Lowerer(n, cfg).lower(qc)
    assert len(fused) < len(raw)
    assert all(len(op.all_qubits) <= max_q for op in fused if op.name == "fusion")
    ref = Statevector(qc).data
    got = _run_ops(n, fused)
    np.testing.assert_allclose(got, ref, atol=5e-6)


def test_fusion_all_diagonal_makes_diag():
    qc = QuantumCircuit(4)
    qc.rz(0.3, 0)
    qc.cp(0.2, 0, 1)
    qc.rzz(0.5, 1, 2)
    qc.t(3)
    qc.cz(2, 3)
    ops = Lowerer(4, FusionConfig(threshold=0, max_qubit=4)).lower(qc)
    assert len(ops) == 1 and ops[0].kind == "diag"
    np.testing.assert_allclose(_run_ops(4, ops), Statevector(qc).data, atol=5e-6)


def test_fuse_ops_controlled_and_perm():
    from aer_metal.ops import Op

    ops = [Op("mcx", [2], None, [0]), Op("swap", [0, 1], None, [2]),
           Op("mat", [1], np.array([[0, 1j], [1j, 0]]), [0, 2]),
           Op("perm", [0, 2], [(1, 2), (0, 3)])]
    psi = np.random.default_rng(0).normal(size=8) + 1j * np.random.default_rng(1).normal(size=8)
    psi /= np.linalg.norm(psi)
    a = MetalStateVector(3, psi)
    for op in ops:
        apply_op(a, op)
    b = MetalStateVector(3, psi)
    apply_op(b, fuse_ops(ops))
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=5e-6)


@pytest.mark.parametrize("n", [15, 18, 20])
def test_fusion_default_threshold_qv(n):
    qc = quantum_volume(n, depth=6, seed=n)
    qc.save_statevector()
    b = MetalSimulator()
    r = b.run(qc, shots=1).result()
    md = r.results[0].metadata
    assert md["fusion"]["applied"]
    sv = r.get_statevector().data
    ref = AerSimulator(method="statevector").run(qc, shots=1).result().get_statevector().data
    assert _fid(sv, ref) > 1 - 1e-4  # float32 over 2^20 amplitudes


@pytest.mark.parametrize("n", [16, 19])
def test_fusion_qft_and_random(n):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for q in range(n):
        qc.rz(0.1 * q + 0.05, q)
    qc.append(QFTGate(n), range(n))
    qc.compose(random_circuit(n, 6, max_operands=2, seed=n), inplace=True)
    tq = transpile(qc, basis_gates=["u", "cx", "cp", "swap"], optimization_level=0)
    tq.save_statevector()
    m = MetalSimulator()
    on = m.run(tq, shots=1, blocking_enable=False).result()
    off = m.run(tq, shots=1, fusion_enable=False, blocking_enable=False).result()
    blk = m.run(tq, shots=1).result()  # default: fusion (max 2) + blocking
    assert on.results[0].metadata["num_ops"] < off.results[0].metadata["num_ops"]
    a, b = on.get_statevector().data, off.get_statevector().data
    ref = AerSimulator(method="statevector").run(tq, shots=1).result().get_statevector().data
    assert _fid(a, ref) > 1 - 1e-4
    assert _fid(b, ref) > 1 - 1e-4
    assert _fid(blk.get_statevector().data, ref) > 1 - 1e-4


def test_sampling_many_measured_qubits():
    """> 20 measured qubits: host sample_sorted path over the full state."""
    n = 22
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.x(3)
    qc.measure(range(n), range(n))
    r = MetalSimulator().run(qc, shots=2000, seed_simulator=1, memory=True).result()
    c = r.get_counts()
    a = "".join("1" if (i != 3) else "0" for i in reversed(range(n)))
    b = "".join("0" if (i != 3) else "1" for i in reversed(range(n)))
    assert set(c) == {a, b}
    assert abs(c[a] - 1000) < 150
    assert len(r.get_memory()) == 2000


def test_fusion_does_not_cross_measure():
    n = 16
    qc = QuantumCircuit(n, 1)
    qc.h(range(n))
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    qc.h(range(n))
    qc.cx(0, 1)
    qc.save_probabilities([0, 1], label="p")
    rm = MetalSimulator().run(qc, shots=2000, seed_simulator=1).result().data(0)["p"]
    ra = AerSimulator().run(qc, shots=2000, seed_simulator=1).result().data(0)["p"]
    np.testing.assert_allclose(rm, ra, atol=0.05)


@pytest.mark.parametrize("max_q", [2, 3, 5])
def test_fusion_barriers_and_global_phase(max_q):
    """Barriers inside a cost-based window used to be put into the fused group
    (crash: barrier has no matrix); global phases are folded into a neighbour."""
    from qiskit.quantum_info import Statevector

    from aer_metal.fusion import FusionConfig, fuse_circuit
    from aer_metal.lowering import Lowerer
    from aer_metal.ops import apply_op
    from aer_metal.statevector import MetalStateVector

    # reproduction found in M5: a barrier on <= max_q qubits inside a window
    n = 3
    qc = random_circuit(n, 15, max_operands=3, seed=1)
    qc.global_phase = 0.7
    qc.barrier()
    qc.compose(random_circuit(n, 5, max_operands=2, seed=101), inplace=True)
    tq = transpile(qc, basis_gates=["u", "cx", "cp", "ccx", "swap", "rz"],
                   optimization_level=0)
    raw = Lowerer(n).lower(tq)
    ops = fuse_circuit(raw, n, FusionConfig(threshold=0, max_qubit=max_q))
    assert not any(o.kind == "gphase" for o in ops)
    sv = MetalStateVector(n)
    for op in ops:
        apply_op(sv, op)
    assert np.abs(sv.to_numpy() - Statevector(tq).data).max() < 1e-5
