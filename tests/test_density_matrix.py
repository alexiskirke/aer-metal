"""Density matrix method (v0.2 N3) vs Qiskit Aer's density_matrix method.

Probabilities / density matrices saved by MetalSimulator(method="density_matrix") are
compared with AerSimulator(method="density_matrix") (double precision) with an absolute
tolerance suited to float32. Counts are compared with the *exact* outcome distribution
(Aer's saved probabilities with the readout error applied classically): every outcome
within Z = 5 standard deviations (+1/N) of its exact probability, and the TVD within the
summed bound (see test_noise.py for the derivation).
"""
from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import DensityMatrix, Kraus, Pauli, SparsePauliOp, SuperOp, random_unitary
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, ReadoutError, amplitude_damping_error,
                              depolarizing_error, kraus_error, pauli_error,
                              phase_damping_error, reset_error, thermal_relaxation_error)

from aer_metal import MetalSimulator
from aer_metal.circuit import apply_circuit
from aer_metal.densitymatrix import MetalDensityMatrix, marginal, reset_superop

ATOL = 2e-5     # per entry, float32 vs double
Z = 5.0
BASIS = ["rz", "sx", "x", "cx", "h"]


# ---------------------------------------------------------------------------
# noise models


def nm_depol():
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.03, 1), ["rz", "sx", "x", "h"])
    nm.add_all_qubit_quantum_error(depolarizing_error(0.06, 2), ["cx"])
    return nm


def nm_relax():
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(thermal_relaxation_error(60, 40, 8), ["sx", "x", "h"])
    nm.add_all_qubit_quantum_error(thermal_relaxation_error(60, 70, 30).expand(
        thermal_relaxation_error(50, 30, 30)), ["cx"])
    return nm


def nm_mixed():
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(amplitude_damping_error(0.05).compose(
        phase_damping_error(0.04)), ["sx", "h"])
    nm.add_all_qubit_quantum_error(pauli_error([("X", 0.02), ("Z", 0.03), ("I", 0.95)]), ["x"])
    nm.add_all_qubit_quantum_error(reset_error(0.02, 0.01), ["rz"])
    nm.add_quantum_error(kraus_error(Kraus(random_unitary(4, seed=3)).compose(
        Kraus([np.sqrt(0.9) * np.eye(4), np.sqrt(0.1) * random_unitary(4, seed=4).data]))
        .data), ["cx"], [0, 1])
    nm.add_all_qubit_quantum_error(depolarizing_error(0.05, 2), ["cx"])
    return nm


def with_readout(nm):
    nm.add_all_qubit_readout_error(ReadoutError([[0.95, 0.05], [0.1, 0.9]]))
    nm.add_readout_error(ReadoutError([[0.8, 0.2], [0.25, 0.75]]), [1])
    return nm


MODELS = {"depol": nm_depol, "relax": nm_relax, "mixed": nm_mixed}


def noisy_circuit(n, depth, seed):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(depth):
        for q in range(n):
            g = rng.integers(4)
            if g == 0:
                qc.h(q)
            elif g == 1:
                qc.sx(q)
            elif g == 2:
                qc.rz(float(rng.uniform(0, 2 * np.pi)), q)
            else:
                qc.x(q)
        for q in range(int(rng.integers(2)), n - 1, 2):
            qc.cx(q, q + 1)
    if n >= 2:
        qc.reset(n - 1)
        qc.h(n - 1)
    return qc


def dm_run(qc, nm, **kw):
    return MetalSimulator(method="density_matrix", noise_model=nm, **kw).run(qc, **kw).result()


def aer_dm(qc, nm, **kw):
    return AerSimulator(method="density_matrix", noise_model=nm).run(qc, **kw).result()


# ---------------------------------------------------------------------------
# the GPU density matrix itself


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7])
def test_gates_match_qiskit(n):
    for seed in range(3):
        qc = random_circuit(n, 10, max_operands=min(n, 4), seed=seed)
        if n >= 3:
            qc.append(UnitaryGate(random_unitary(8, seed=seed)), [n - 1, 0, 1])
            qc.mcx([0, 1], n - 1)
            qc.cswap(0, 1, 2)
        dm = MetalDensityMatrix(n)
        apply_circuit(dm, qc)
        assert np.abs(dm.to_numpy() - DensityMatrix(qc).data).max() < ATOL


def test_superop_reset_partial_trace_expval():
    n = 4
    qc = random_circuit(n, 6, max_operands=2, seed=7)
    dm = MetalDensityMatrix(n)
    apply_circuit(dm, qc)
    ref = DensityMatrix(qc)
    err = amplitude_damping_error(0.3).compose(depolarizing_error(0.2, 1))
    S = SuperOp(err.to_quantumchannel())
    dm.apply_superop([2], S.data)
    ref = ref.evolve(S, qargs=[2])
    err2 = depolarizing_error(0.3, 2)
    dm.apply_superop([3, 0], SuperOp(err2.to_quantumchannel()).data)
    ref = ref.evolve(SuperOp(err2.to_quantumchannel()), qargs=[3, 0])
    assert np.abs(dm.to_numpy() - ref.data).max() < ATOL
    # reduced density matrix, qubits in a non-sorted order (qubits[0] = LSB)
    from qiskit.quantum_info import partial_trace
    red = partial_trace(ref, [1, 2]).data  # qubits (0, 3), 0 = LSB
    got = dm.reduced_density_matrix([3, 0])  # 3 = LSB
    swapped = red.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    assert np.abs(got - swapped).max() < ATOL
    assert np.abs(dm.reduced_density_matrix([0, 3]) - red).max() < ATOL
    for label in ["XZ", "YY", "ZI", "XYZX"]:
        qs = [0, 2] if len(label) == 2 else [0, 1, 2, 3]
        want = ref.expectation_value(Pauli(label), qs).real
        assert abs(dm.expval_pauli_label(label, qs) - want) < ATOL
    p = dm.probabilities([3, 1])
    assert np.abs(p - ref.probabilities([3, 1])).max() < ATOL
    # reset channel = Aer's reset superoperator
    dm.apply_reset([1, 2])
    want = ref.evolve(SuperOp(reset_superop(1)), qargs=[1]).evolve(SuperOp(reset_superop(1)),
                                                                    qargs=[2])
    assert np.abs(dm.to_numpy() - want.data).max() < ATOL
    assert abs(dm.trace() - 1) < 1e-5


def test_marginal_order():
    rng = np.random.default_rng(0)
    p = rng.random(32)
    p /= p.sum()
    T = p.reshape([2] * 5)
    got = marginal(p, 5, [4, 1])
    want = np.zeros(4)
    for i in range(32):
        want[((i >> 4) & 1) | (((i >> 1) & 1) << 1)] += p[i]
    assert np.allclose(got, want)
    assert T.shape == (2,) * 5


def test_initialize_component():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)
    v = random_unitary(2, seed=1).data[:, 0]
    dm = MetalDensityMatrix(3)
    apply_circuit(dm, qc)
    dm.initialize_component([1], v)
    ref = DensityMatrix(qc).data
    psi1 = np.outer(v, v.conj())
    # qubit 1 is |0>: rho' = rho with qubit 1 replaced by |v><v|
    r = ref.reshape([2] * 6)  # axes q2 q1 q0 | q2 q1 q0
    red = np.einsum("aibcid->abcd", r)  # q2 q0 | q2 q0
    want = np.einsum("abcd,ij->aibcjd", red, psi1).reshape(8, 8)
    assert np.abs(dm.to_numpy() - want).max() < ATOL


# ---------------------------------------------------------------------------
# backend vs Aer density_matrix: exact probabilities


@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.parametrize("n", [2, 4, 9])
def test_probabilities_vs_aer(model, n):
    """n = 9 > fusion threshold 7: superoperator fusion is applied (as in Aer)."""
    nm = MODELS[model]()
    qc = noisy_circuit(n, 6, seed=n)
    qc.save_probabilities(label="p")
    qc.save_density_matrix([0, n - 1], label="rho")
    qc.save_expectation_value(SparsePauliOp(["Z" * n, "X" + "I" * (n - 2) + "Y"],
                                            [0.5, 0.25]), list(range(n)), label="e")
    m = dm_run(qc, nm)
    a = aer_dm(qc, nm)
    assert m.results[0].metadata["method"] == "density_matrix"
    assert m.results[0].metadata["noise"] == a.results[0].metadata["noise"] == "superop"
    assert m.results[0].metadata["fusion"]["applied"] == a.results[0].metadata["fusion"]["applied"]
    assert np.abs(m.data(0)["p"] - a.data(0)["p"]).max() < ATOL
    assert np.abs(m.data(0)["rho"].data - a.data(0)["rho"].data).max() < ATOL
    assert abs(m.data(0)["e"] - a.data(0)["e"]) < ATOL


def test_fusion_does_not_change_result():
    nm = nm_mixed()
    qc = noisy_circuit(9, 8, seed=2)
    qc.save_density_matrix(label="rho")
    on = dm_run(qc, nm)
    off = dm_run(qc, nm, fusion_enable=False)
    assert on.results[0].metadata["fusion"]["applied"]
    assert on.results[0].metadata["num_ops"] < off.results[0].metadata["num_ops"]
    assert np.abs(on.data(0)["rho"].data - off.data(0)["rho"].data).max() < ATOL


def test_save_state_and_amplitudes_sq():
    nm = nm_relax()
    qc = noisy_circuit(3, 3, seed=1)
    qc.save_amplitudes_squared([0, 3, 7], label="a")
    qc.save_state()
    m, a = dm_run(qc, nm), aer_dm(qc, nm)
    assert set(m.data(0)) == set(a.data(0)) == {"a", "density_matrix"}
    assert isinstance(m.data(0)["density_matrix"], DensityMatrix)
    assert np.abs(m.data(0)["density_matrix"].data - a.data(0)["density_matrix"].data).max() < ATOL
    assert np.abs(np.asarray(m.data(0)["a"]) - np.asarray(a.data(0)["a"])).max() < ATOL


def test_error_vs_depth():
    """float32 accumulation: max abs error of the probabilities vs Aer (double) grows
    slowly with depth (numbers recorded in docs/NOISE_DESIGN.md section 8)."""
    nm = nm_depol()
    errs = []
    for depth in (10, 50, 200):
        qc = noisy_circuit(6, depth, seed=depth)
        qc.save_probabilities(label="p")
        e = np.abs(dm_run(qc, nm).data(0)["p"] - aer_dm(qc, nm).data(0)["p"]).max()
        errs.append(e)
    print("max abs error vs depth (6 q, depth 10/50/200):", errs)
    assert max(errs) < 1e-4


# ---------------------------------------------------------------------------
# counts


def exact_counts_dist(qc_unmeasured, nm, n):
    """Exact distribution of the reported bitstrings of measure_all on qc_unmeasured
    (Aer DM probabilities, then the per-qubit readout assignment matrices)."""
    q = qc_unmeasured.copy()
    q.save_probabilities(label="p")
    p = aer_dm(q, nm).data(0)["p"]
    T = np.asarray(p).reshape([2] * n)  # axis j <-> qubit n-1-j
    for qb in range(n):
        ro = nm._local_readout_errors.get((qb,), nm._default_readout_error)
        if ro is None:
            continue
        P = np.asarray(ro.probabilities)  # P[actual][reported]
        ax = n - 1 - qb
        T = np.moveaxis(np.tensordot(T, P, axes=([ax], [0])), -1, ax)
    flat = T.reshape(-1)
    return {format(i, f"0{n}b"): float(v) for i, v in enumerate(flat) if v > 0}


def check_exact(counts, dist, shots):
    tvd = bound = 0.0
    for k in set(counts) | set(dist):
        f, p = counts.get(k, 0) / shots, dist.get(k, 0.0)
        lim = Z * np.sqrt(max(p * (1 - p), 0) / shots) + 1 / shots
        assert abs(f - p) <= lim, (k, f, p)
        tvd += 0.5 * abs(f - p)
        bound += 0.5 * lim
    assert tvd <= bound


@pytest.mark.parametrize("model", list(MODELS))
def test_counts_exact(model):
    n, shots = 4, 20000
    nm = with_readout(MODELS[model]())
    qc = noisy_circuit(n, 4, seed=5)
    qm = qc.copy()
    qm.measure_all()
    r = MetalSimulator(noise_model=nm).run(qm, shots=shots, seed_simulator=3).result()
    md = r.results[0].metadata
    assert md["method"] == "density_matrix" and md["measure_sampling"]  # automatic
    check_exact(r.get_counts(), exact_counts_dist(qc, nm, n), shots)


def test_mid_circuit_measure_and_if():
    """Mid-circuit measurement + if_test: the density matrix is branched per outcome
    (Aer apply_measure on the density matrix); compared with Aer's density matrix."""
    nm = with_readout(nm_depol())
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(2)
    qc.h(0)
    qc.reset(1)
    qc.sx(1)
    qc.measure([0, 1, 2], [0, 1, 2])
    shots, ref_shots = 20000, 400000
    m = MetalSimulator(method="density_matrix", noise_model=nm).run(
        qc, shots=shots, seed_simulator=1).result()
    a = AerSimulator(method="density_matrix", noise_model=nm).run(
        qc, shots=ref_shots, seed_simulator=2).result()
    assert m.results[0].metadata["method"] == "density_matrix"
    assert not m.results[0].metadata["measure_sampling"]
    cm, ca = m.get_counts(), a.get_counts()
    for k in set(cm) | set(ca):
        f, g = cm.get(k, 0) / shots, ca.get(k, 0) / ref_shots
        p = (f * shots + g * ref_shots) / (shots + ref_shots)
        lim = Z * np.sqrt(p * (1 - p) * (1 / shots + 1 / ref_shots)) + 1 / shots
        assert abs(f - g) <= lim, (k, f, g)


def test_kraus_and_superop_instructions():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.append(Kraus(amplitude_damping_error(0.4).to_quantumchannel()).to_instruction(), [1])
    qc.save_density_matrix(label="rho")
    m = MetalSimulator(method="density_matrix").run(qc).result()
    a = AerSimulator(method="density_matrix").run(qc).result()
    assert np.abs(m.data(0)["rho"].data - a.data(0)["rho"].data).max() < ATOL


# ---------------------------------------------------------------------------
# automatic method choice (Aer Controller::automatic_simulation_method)


def _methods(qc, nm, shots):
    m = MetalSimulator(noise_model=nm).run(qc, shots=shots, seed_simulator=1).result()
    a = AerSimulator(noise_model=nm).run(qc, shots=shots, seed_simulator=1).result()
    am = a.results[0].metadata["method"]
    return m.results[0].metadata["method"], "statevector" if am == "stabilizer" else am


@pytest.mark.parametrize("case", ["dm", "few_shots", "ideal", "initialize", "conditional",
                                  "save_sv", "readout_only", "gate_after_measure"])
def test_automatic_matches_aer(case):
    nm = nm_relax()
    qc = noisy_circuit(3, 2, seed=0)
    shots = 100
    if case == "few_shots":
        shots = 8
    elif case == "ideal":
        nm = None
    elif case == "readout_only":
        nm = NoiseModel()
        nm.add_all_qubit_readout_error(ReadoutError([[0.9, 0.1], [0.1, 0.9]]))
    elif case == "initialize":
        q = QuantumCircuit(3)
        q.initialize([0, 1, 0, 0, 0, 0, 0, 0])
        qc = q.compose(qc)
    elif case == "save_sv":
        qc.save_statevector()
    qc.measure_all()
    if case == "conditional":
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(1)
    if case == "gate_after_measure":
        qc.x(0)
    got, want = _methods(qc, nm, shots)
    assert got == want, (case, got, want)


def test_forced_density_matrix_rejects_statevector_saves():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.save_statevector()
    with pytest.raises(ValueError, match="density_matrix"):
        MetalSimulator(method="density_matrix").run(qc).result()
    with pytest.raises(ValueError):
        MetalSimulator(method="stabilizer")


@pytest.mark.parametrize("case", ["remeasure", "cond_remeasure"])
def test_automatic_truncation(case):
    """Aer truncates ops that feed no later result before deciding can_sample:
    an op after the final measurement does not stop the density matrix choice,
    one that feeds a later measurement does."""
    qc = noisy_circuit(3, 2, seed=0)
    qc.measure_all()
    if case == "remeasure":
        qc.x(0)
        qc.measure(0, 0)
    else:
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(1)
        qc.measure(1, 1)
    got, want = _methods(qc, nm_relax(), 100)
    assert got == want == "statevector"


def test_forced_initialize_and_state_preparation():
    """Not density-matrix instructions in Aer; aer-metal runs them when the method is
    forced (subset initialize = reset channel + load). Reference: qiskit DensityMatrix."""
    from qiskit.circuit.library import StatePreparation
    from qiskit.quantum_info import random_statevector

    v = random_statevector(8, seed=1).data
    w = random_statevector(2, seed=2).data
    a = QuantumCircuit(3)
    a.initialize(v, [2, 0, 1])
    a.h(1)
    a.initialize(w, [1])
    b = QuantumCircuit(3)
    b.h(0)
    b.append(StatePreparation(w), [2])  # targets in |0>: loaded directly
    b.cx(2, 1)
    c = QuantumCircuit(3)
    c.h(0)
    c.cx(0, 2)
    c.append(StatePreparation(w), [2])  # targets not |0>: its definition
    for qc in (a, b, c):
        ref = DensityMatrix(qc).data
        q = qc.copy()
        q.save_density_matrix(label="rho")
        got = MetalSimulator(method="density_matrix").run(q).result().data(0)["rho"].data
        assert np.abs(got - ref).max() < ATOL
