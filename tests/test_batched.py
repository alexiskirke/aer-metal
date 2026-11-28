"""Batched GPU trajectories (v0.2 N2): batch-size invariance and paths not covered
by test_noise.py (which runs every noise test both batched and with shot branching)."""
from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (PauliLindbladError, amplitude_damping_error,
                              depolarizing_error, reset_error, thermal_relaxation_error)
from qiskit.quantum_info import PauliList

from aer_metal import MetalSimulator
from test_noise import RO, compare, layered, model

SHOTS = 20000
REF_SHOTS = 400000


def _models():
    return {
        "depol+ro": model(depolarizing_error(0.05, 1), depolarizing_error(0.08, 2), ro=RO),
        "thermal": model(thermal_relaxation_error(50e3, 30e3, 2e3),
                         thermal_relaxation_error(50e3, 30e3, 4e3).expand(
                             thermal_relaxation_error(50e3, 30e3, 4e3))),
        "amp-damp(kraus)": model(amplitude_damping_error(0.15), depolarizing_error(0.05, 2)),
        "reset": model(reset_error(0.05, 0.03), depolarizing_error(0.05, 2), ro=RO),
        "lindblad": model(PauliLindbladError(PauliList(["X", "Z"]), [0.05, 0.02]),
                          depolarizing_error(0.05, 2)),
    }


def mid_circuit(n=3):
    qc = QuantumCircuit(n, 2 * n)
    for q in range(n):
        qc.h(q)
    qc.cx(0, 1)
    qc.measure(range(n), range(n))
    qc.rx(0.7, 0)
    qc.cx(0, 2)
    qc.reset(1)
    qc.h(1)
    qc.measure(range(n), range(n, 2 * n))
    return qc


@pytest.mark.parametrize("name", list(_models()))
def test_batch_size_does_not_change_results(name):
    nm = _models()[name]
    for qc in (layered(3, 2, seed=4), mid_circuit()):
        mems = []
        for mb in (1, 64, None):
            r = MetalSimulator(method="statevector", noise_model=nm, batched_shots_gpu_max_batch=mb).run(
                qc, shots=300, seed_simulator=5, memory=True).result()
            md = r.results[0].metadata
            assert md["batched_shots"] is True
            assert md["batch_size"] == (mb or 512)
            mems.append(r.get_memory())
        assert mems[0] == mems[1] == mems[2]


def test_shots_not_a_power_of_two():
    nm = _models()["depol+ro"]
    r = MetalSimulator(method="statevector", noise_model=nm, batched_shots_gpu_max_batch=256).run(
        layered(3, 2), shots=1000, seed_simulator=1, memory=True).result()
    md = r.results[0].metadata
    assert md["batch_rounds"] == 4 and len(r.get_memory()) == 1000
    assert sum(r.get_counts().values()) == 1000


@pytest.mark.parametrize("name", ["depol+ro", "thermal", "amp-damp(kraus)", "reset"])
def test_mid_circuit_measure_reset_vs_aer(name):
    nm = _models()[name]
    qc = mid_circuit()
    m = MetalSimulator(method="statevector", noise_model=nm).run(qc, shots=SHOTS, seed_simulator=2).result()
    assert m.results[0].metadata["batched_shots"] is True
    # mid-circuit measurements make Aer run per shot: a smaller reference
    ref = AerSimulator(method="density_matrix", noise_model=nm).run(
        qc, shots=REF_SHOTS // 4, seed_simulator=3).result()
    tvd, bound, worst = compare(m.get_counts(), ref.get_counts(), SHOTS, REF_SHOTS // 4)
    assert worst is None and tvd <= bound, (tvd, bound, worst)


def test_fused_and_blocked_ops_on_batch_state():
    # 15 qubits: above the fusion threshold (14), so fused + cache-blocked ops run on
    # the (15 + b)-qubit batch state; noise only on cx, so long noise-free 1q runs fuse
    nm = model(depolarizing_error(0.02, 2), gates1=("cx",), ro=RO)
    n = 15
    rng = np.random.default_rng(3)
    qc = QuantumCircuit(n, 4)
    for _ in range(3):
        for q in range(n):
            qc.rx(float(rng.uniform(0, 3)), q)
            qc.rz(float(rng.uniform(0, 3)), q)
        for q in range(0, n - 1, 2):
            qc.cx(q, q + 1)
    qc.measure([0, 5, 9, 14], range(4))
    m = MetalSimulator(method="statevector", noise_model=nm).run(qc, shots=SHOTS, seed_simulator=6).result()
    md = m.results[0].metadata
    assert md["batched_shots"] is True and md["fusion"]["applied"]
    ref = AerSimulator(method="density_matrix", noise_model=nm).run(
        qc, shots=REF_SHOTS, seed_simulator=7).result()
    tvd, bound, worst = compare(m.get_counts(), ref.get_counts(), SHOTS, REF_SHOTS)
    assert worst is None and tvd <= bound, (tvd, bound, worst)


def test_above_max_qubits_uses_branching():
    nm = _models()["depol+ro"]
    r = MetalSimulator(method="statevector", noise_model=nm, batched_shots_gpu_max_qubits=2).run(
        layered(3, 1), shots=200, seed_simulator=1).result()
    assert not r.results[0].metadata.get("batched_shots")


def init_mid(n=4):
    """initialize on a subset of qubits after noisy gates (lowered to reset + init_comp)."""
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    qc.cx(0, 1)
    qc.rx(0.4, 3)
    v = np.array([0.6, 0.0, 0.48j, 0.64])
    qc.initialize(v / np.linalg.norm(v), [1, 2])
    qc.cx(1, 3)
    qc.h(2)
    qc.cx(2, 0)
    qc.measure(range(n), range(n))
    return qc


@pytest.mark.parametrize("name", ["depol+ro", "thermal", "amp-damp(kraus)"])
def test_initialize_subset_runs_batched_vs_aer(name):
    nm = _models()[name]
    qc = init_mid()
    m = MetalSimulator(method="statevector", noise_model=nm).run(
        qc, shots=SHOTS, seed_simulator=8).result()
    assert m.results[0].metadata["batched_shots"] is True
    # Aer's density matrix rejects initialize: statevector trajectories as reference
    ref = AerSimulator(method="statevector", noise_model=nm).run(
        qc, shots=REF_SHOTS // 4, seed_simulator=9).result()
    tvd, bound, worst = compare(m.get_counts(), ref.get_counts(), SHOTS, REF_SHOTS // 4)
    assert worst is None and tvd <= bound, (tvd, bound, worst)


def test_initialize_subset_batch_size_invariant():
    nm = _models()["depol+ro"]
    mems = [MetalSimulator(method="statevector", noise_model=nm, batched_shots_gpu_max_batch=mb).run(
        init_mid(), shots=300, seed_simulator=5, memory=True).result().get_memory()
        for mb in (1, 64, None)]
    assert mems[0] == mems[1] == mems[2]


def _hrx_model():
    # noise only on h / rx (+ readout): the u/cx decomposition of state_preparation is
    # noise-free, so Aer on the decomposed circuit is an exact reference
    return model(depolarizing_error(0.06, 1), gates1=("h", "rx"), ro=RO)


def _ref_decomposed(qc, nm):
    from qiskit import transpile
    tc = transpile(qc, basis_gates=["u", "cx", "h", "rx"], optimization_level=0)
    assert "state_preparation" not in tc.count_ops()
    return AerSimulator(method="density_matrix", noise_model=nm).run(
        tc, shots=REF_SHOTS, seed_simulator=4).result()


def test_full_register_initialize_mid_circuit_batched_vs_aer():
    nm = _models()["depol+ro"]
    qc = QuantumCircuit(3, 3)
    qc.h(range(3))
    qc.cx(0, 1)
    v = np.array([0.5, 0.1, 0.0, 0.3j, 0.6, 0.0, 0.2, 0.5])
    qc.initialize(v / np.linalg.norm(v), range(3))
    qc.rx(0.3, 1)
    qc.cx(1, 2)
    qc.measure(range(3), range(3))
    m = MetalSimulator(method="statevector", noise_model=nm).run(
        qc, shots=SHOTS, seed_simulator=8).result()
    assert m.results[0].metadata["batched_shots"] is True
    ref = AerSimulator(method="statevector", noise_model=nm).run(
        qc, shots=REF_SHOTS // 4, seed_simulator=9).result()
    tvd, bound, worst = compare(m.get_counts(), ref.get_counts(), SHOTS, REF_SHOTS // 4)
    assert worst is None and tvd <= bound, (tvd, bound, worst)


@pytest.mark.parametrize("targets_zero", [True, False])
def test_state_preparation_mid_circuit_batched_vs_aer(targets_zero):
    from qiskit.circuit.library import StatePreparation
    nm = _hrx_model()
    qc = QuantumCircuit(4, 4)
    qc.h(0)
    qc.rx(0.8, 3)
    if not targets_zero:
        qc.h(1)  # targets 1, 2 not in |00>: the definition runs on the batch
    v = np.array([0.3, 0.5j, 0.0, 0.81])
    qc.append(StatePreparation(v / np.linalg.norm(v)), [1, 2])
    qc.h(2)
    qc.rx(0.5, 1)
    qc.measure(range(4), range(4))
    m = MetalSimulator(method="statevector", noise_model=nm).run(
        qc, shots=SHOTS, seed_simulator=8).result()
    assert m.results[0].metadata["batched_shots"] is True
    ref = _ref_decomposed(qc, nm)
    tvd, bound, worst = compare(m.get_counts(), ref.get_counts(), SHOTS, REF_SHOTS)
    assert worst is None and tvd <= bound, (tvd, bound, worst)
