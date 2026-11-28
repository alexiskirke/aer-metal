"""Noise simulation vs Qiskit Aer (v0.2, trajectories on the statevector).

Counts from MetalSimulator(method="statevector", noise_model=nm) are compared with a high-shot reference
from AerSimulator(noise_model=nm) (density_matrix method, which samples from the
exact noisy distribution, so its own shot noise is small).

Shot-noise bound: for outcome i with probability p_i, the difference of two
independent empirical frequencies with N and R shots has standard deviation
sigma_i = sqrt(p_i (1 - p_i) (1/N + 1/R)). We require |f_i - g_i| <= Z sigma_i + 1/N
for every outcome with Z = 5 (per-outcome false-failure rate ~6e-7, so < 1e-4 over
all outcomes of all tests), and report TVD = 1/2 sum |f_i - g_i| against
1/2 sum (Z sigma_i + 1/N). Seeds are fixed, so the tests are deterministic.
"""
from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (NoiseModel, PauliError, PauliLindbladError, ReadoutError,
                              amplitude_damping_error, coherent_unitary_error,
                              depolarizing_error, kraus_error, mixed_unitary_error,
                              pauli_error, phase_amplitude_damping_error,
                              phase_damping_error, reset_error,
                              thermal_relaxation_error)

from aer_metal import MetalSimulator

Z = 5.0
SHOTS = 20000
REF_SHOTS = 400000


@pytest.fixture(autouse=True, params=["batched", "branching"])
def trajectory_mode(request, monkeypatch):
    """Every test runs twice: batched GPU trajectories (default) and shot branching."""
    if request.param == "branching":
        orig = MetalSimulator._default_options.__func__

        def opts(cls):
            o = orig(cls)
            o.update_options(batched_shots_gpu=False)
            return o
        monkeypatch.setattr(MetalSimulator, "_default_options", classmethod(opts))
    return request.param


def _freqs(counts, shots):
    return {k: v / shots for k, v in counts.items()}


def compare(metal_counts, ref_counts, shots, ref_shots):
    f, g = _freqs(metal_counts, shots), _freqs(ref_counts, ref_shots)
    keys = set(f) | set(g)
    tvd = bound = 0.0
    worst = None
    for k in keys:
        a, b = f.get(k, 0.0), g.get(k, 0.0)
        p = (a * shots + b * ref_shots) / (shots + ref_shots)
        sig = np.sqrt(max(p * (1 - p), 0.0) * (1 / shots + 1 / ref_shots))
        lim = Z * sig + 1.0 / shots
        tvd += 0.5 * abs(a - b)
        bound += 0.5 * lim
        if abs(a - b) > lim and (worst is None or abs(a - b) / lim > worst[1]):
            worst = (k, abs(a - b) / lim, a, b)
    return tvd, bound, worst


def run_both(qc, nm, shots=SHOTS, seed=11, ref_method="density_matrix", ref_shots=REF_SHOTS):
    m = MetalSimulator(method="statevector", noise_model=nm).run(qc, shots=shots, seed_simulator=seed).result()
    ref = AerSimulator(method=ref_method, noise_model=nm).run(
        qc, shots=ref_shots, seed_simulator=seed + 1).result()
    return m, ref


def check(qc, nm, shots=SHOTS, ref_method="density_matrix", ref_shots=REF_SHOTS,
          expect_noise=None):
    m, ref = run_both(qc, nm, shots, ref_method=ref_method, ref_shots=ref_shots)
    tvd, bound, worst = compare(m.get_counts(), ref.get_counts(), shots, ref_shots)
    assert worst is None, f"outcome {worst[0]}: metal {worst[2]:.5f} vs aer {worst[3]:.5f} " \
                          f"({worst[1]:.2f}x the bound); TVD {tvd:.4f} (bound {bound:.4f})"
    assert tvd <= bound
    # same noise method as Aer's statevector simulator picks
    aer_sv = AerSimulator(method="statevector", noise_model=nm).run(
        qc, shots=4, seed_simulator=1).result()
    want = aer_sv.results[0].metadata.get("noise")
    got = m.results[0].metadata["noise"]
    assert got == want, (got, want)
    if expect_noise is not None:
        assert got == expect_noise
    return m


# ---------------------------------------------------------------------------
# circuits


def ghz_like(n=3, measure=True):
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.x(n - 1)
    qc.sx(0)
    if measure:
        qc.measure(range(n), range(n))
    return qc


def layered(n=4, depth=3, seed=0):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n, n)
    for _ in range(depth):
        for q in range(n):
            qc.rx(float(rng.uniform(0, np.pi)), q)
            qc.rz(float(rng.uniform(0, np.pi)), q)
        for q in range(0, n - 1, 2):
            qc.cx(q, q + 1)
        for q in range(1, n - 1, 2):
            qc.cx(q, q + 1)
    qc.measure(range(n), range(n))
    return qc


def model(err1, err2=None, gates1=("h", "x", "sx", "rx", "rz"), ro=None):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(err1, list(gates1))
    if err2 is not None:
        nm.add_all_qubit_quantum_error(err2, ["cx"])
    if ro is not None:
        nm.add_all_qubit_readout_error(ro)
    return nm


RO = ReadoutError([[0.93, 0.07], [0.12, 0.88]])

# ---------------------------------------------------------------------------
# standard errors


def test_depolarizing_and_readout():
    nm = model(depolarizing_error(0.05, 1), depolarizing_error(0.08, 2), ro=RO)
    check(ghz_like(3), nm, expect_noise="circuit")
    check(layered(4, 3), nm, expect_noise="circuit")


def test_amplitude_damping_kraus_method():
    nm = model(amplitude_damping_error(0.15), depolarizing_error(0.05, 2))
    m = check(layered(4, 2, seed=1), nm, expect_noise="kraus")
    assert m.results[0].metadata["measure_sampling"] is False


def test_phase_damping():
    nm = model(phase_damping_error(0.3))
    check(layered(3, 3, seed=2), nm, expect_noise="kraus")


def test_phase_amplitude_damping():
    nm = model(phase_amplitude_damping_error(0.1, 0.2, excited_state_population=0.1))
    check(layered(3, 2, seed=3), nm, expect_noise="kraus")


def test_thermal_relaxation_t2_le_t1_is_mixture_with_reset():
    err = thermal_relaxation_error(50e3, 40e3, 8e3)  # T2 <= T1: unitary + reset mixture
    nm = model(err, err.tensor(err))
    check(layered(3, 2, seed=4), nm, expect_noise="circuit")


def test_thermal_relaxation_t2_gt_t1_is_kraus():
    err = thermal_relaxation_error(30e3, 50e3, 6e3, excited_state_population=0.05)
    nm = model(err, err.tensor(err))
    check(layered(3, 2, seed=5), nm, expect_noise="kraus")


def test_pauli_errors():
    nm = model(pauli_error([("X", 0.05), ("Y", 0.03), ("Z", 0.07), ("I", 0.85)]),
               pauli_error([("XZ", 0.06), ("YI", 0.04), ("II", 0.9)]))
    check(layered(4, 2, seed=6), nm, expect_noise="circuit")


def test_pauli_error_class_and_lindblad():
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(PauliError(["I", "X", "Z"], [0.9, 0.06, 0.04]), ["rx", "h"])
    nm.add_all_qubit_quantum_error(PauliLindbladError(["XX", "ZI", "IY"], [0.03, 0.05, 0.02]),
                                   ["cx"])
    check(layered(4, 2, seed=7), nm)


def test_coherent_mixed_unitary_reset_and_kraus_errors():
    from qiskit.circuit.library import RXGate

    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(coherent_unitary_error(RXGate(0.3).to_matrix()), ["h"])
    nm.add_all_qubit_quantum_error(
        mixed_unitary_error([(np.eye(2), 0.8), (np.array([[0, 1], [1, 0]]), 0.2)]), ["sx"])
    nm.add_all_qubit_quantum_error(reset_error(0.1, 0.05), ["x"])
    check(ghz_like(3), nm, expect_noise="circuit")
    k = amplitude_damping_error(0.2).to_quantumchannel()
    from qiskit.quantum_info import Kraus

    nm.add_all_qubit_quantum_error(kraus_error(Kraus(k).data), ["rz"])
    qc = ghz_like(3, measure=False)
    qc.rz(0.4, 0)
    qc.rz(0.2, 2)
    qc.measure_all(add_bits=False)
    check(qc, nm, expect_noise="kraus")


# ---------------------------------------------------------------------------
# noise-model semantics


def test_readout_only_keeps_measure_sampling():
    nm = NoiseModel()
    nm.add_all_qubit_readout_error(RO)
    nm.add_readout_error(ReadoutError([[0.8, 0.2], [0.3, 0.7]]), [1])
    m = check(ghz_like(3), nm, expect_noise="readout")
    assert m.results[0].metadata["measure_sampling"] is True


def test_qubit_specific_overrides_default():
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.02, 1), ["x", "h", "sx"])
    nm.add_quantum_error(pauli_error([("X", 0.3), ("I", 0.7)]), ["x"], [2])
    nm.add_quantum_error(depolarizing_error(0.3, 2), ["cx"], [0, 1])
    check(ghz_like(3), nm)


def test_measure_and_reset_errors():
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(pauli_error([("X", 0.1), ("I", 0.9)]), ["measure"])
    nm.add_all_qubit_quantum_error(pauli_error([("X", 0.2), ("I", 0.8)]), ["reset"])
    nm.add_all_qubit_readout_error(RO)
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.reset(1)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    check(qc, nm, ref_method="statevector", ref_shots=200000)


def test_gate_label_selects_error():
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(pauli_error([("X", 0.4), ("I", 0.6)]), ["noisy_id"])
    nm.add_all_qubit_quantum_error(pauli_error([("Z", 0.5), ("I", 0.5)]), ["x"])
    qc = QuantumCircuit(2, 2)
    from qiskit.circuit.library import IGate, XGate

    qc.append(IGate(label="noisy_id"), [0])

    qc.append(XGate(label="noisy_id"), [1])  # label wins over the name 'x'
    qc.measure([0, 1], [0, 1])
    check(qc, nm, ref_method="statevector", ref_shots=200000)


def test_quantum_channel_instruction_and_kraus_instruction():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.append(depolarizing_error(0.3, 1).to_instruction(), [0])
    qc.cx(0, 1)
    qc.append(amplitude_damping_error(0.4).to_instruction(), [1])
    qc.measure([0, 1], [0, 1])
    check(qc, None, expect_noise="kraus")
    from qiskit.quantum_info import Kraus

    qc2 = QuantumCircuit(2, 2)
    qc2.x(0)
    qc2.h(1)
    qc2.append(Kraus(amplitude_damping_error(0.35).to_quantumchannel()), [0])
    qc2.measure([0, 1], [0, 1])
    m = check(qc2, None, ref_method="statevector", ref_shots=200000)
    assert m.results[0].metadata["noise"] == "ideal"


def test_mid_circuit_measure_and_control_flow():
    nm = model(depolarizing_error(0.05, 1), depolarizing_error(0.1, 2), ro=RO)
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(2)
    qc.h(1)
    qc.measure([1, 2], [1, 2])
    check(qc, nm, ref_method="statevector", ref_shots=200000)


def test_noise_from_backend():
    from qiskit import transpile
    from qiskit.providers.fake_provider import GenericBackendV2

    be = GenericBackendV2(4, seed=3)
    nm = NoiseModel.from_backend(be)
    qc = transpile(layered(4, 2, seed=8), be, seed_transpiler=1, optimization_level=0)
    check(qc, nm, shots=10000, ref_shots=200000)


def test_transpile_targets_noise_basis():
    from qiskit import transpile

    nm = NoiseModel(basis_gates=["rz", "sx", "cx"])
    nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 1), ["sx"])
    be = MetalSimulator(method="statevector", noise_model=nm)
    ops = set(transpile(layered(3, 1), be, optimization_level=0).count_ops())
    assert ops <= {"rz", "sx", "cx", "measure", "barrier"}


def test_seed_reproducible_and_memory():
    nm = model(depolarizing_error(0.1, 1), depolarizing_error(0.1, 2), ro=RO)
    be = MetalSimulator(method="statevector", noise_model=nm)
    a = be.run(layered(3, 2), shots=500, seed_simulator=5, memory=True).result()
    b = be.run(layered(3, 2), shots=500, seed_simulator=5, memory=True).result()
    assert a.get_counts() == b.get_counts()
    assert a.get_memory() == b.get_memory()
    assert len(a.get_memory()) == 500


def test_many_branches_do_not_hang():
    # > 64 live states once hung the Metal command queue
    nm = model(depolarizing_error(0.2, 1), depolarizing_error(0.2, 2))
    m = MetalSimulator(method="statevector", noise_model=nm, batched_shots_gpu=False).run(
        layered(5, 3), shots=3000, seed_simulator=1).result()
    assert m.results[0].metadata["num_branches"] > 64


def test_per_shot_fallback_matches():
    nm = model(depolarizing_error(0.05, 1), depolarizing_error(0.08, 2), ro=RO)
    qc = layered(3, 2, seed=9)
    m = MetalSimulator(method="statevector", noise_model=nm, shot_branching_max_branches=8,
                       batched_shots_gpu=False).run(
        qc, shots=SHOTS, seed_simulator=3).result()
    assert m.results[0].metadata["shot_branching"] == "fallback"
    ref = AerSimulator(method="density_matrix", noise_model=nm).run(
        qc, shots=REF_SHOTS, seed_simulator=4).result()
    tvd, bound, worst = compare(m.get_counts(), ref.get_counts(), SHOTS, REF_SHOTS)
    assert worst is None and tvd <= bound


# ---------------------------------------------------------------------------
# primitives


@pytest.mark.parametrize("qubits", [[0], [3], [1, 4], [4, 0], [2, 0, 3]])
def test_reduced_density_matrix(qubits):
    from qiskit.quantum_info import DensityMatrix, Statevector, partial_trace

    from aer_metal.statevector import MetalStateVector

    rng = np.random.default_rng(len(qubits) + qubits[0])
    v = rng.normal(size=32) + 1j * rng.normal(size=32)
    v /= np.linalg.norm(v)
    sv = MetalStateVector(5, v.astype(np.complex64))
    got = sv.reduced_density_matrix(qubits)
    rest = [q for q in range(5) if q not in qubits]
    rho = partial_trace(Statevector(v), rest)  # ordered by ascending qubit
    order = sorted(qubits)
    perm = [order.index(q) for q in qubits]  # want qubits[0] as LSB
    want = DensityMatrix(rho).data.reshape([2] * (2 * len(qubits)))
    k = len(qubits)
    axes = [k - 1 - perm[k - 1 - j] for j in range(k)]
    want = want.transpose(axes + [k + a for a in axes]).reshape(1 << k, 1 << k)
    assert np.abs(got - want).max() < 2e-6


def test_kraus_probabilities():
    from aer_metal.executor import kraus_probabilities
    from aer_metal.statevector import MetalStateVector
    from qiskit.quantum_info import Kraus

    rng = np.random.default_rng(3)
    v = rng.normal(size=64) + 1j * rng.normal(size=64)
    v /= np.linalg.norm(v)
    sv = MetalStateVector(6, v.astype(np.complex64))
    err = amplitude_damping_error(0.3).tensor(phase_damping_error(0.2))
    mats = Kraus(err.to_quantumchannel()).data
    p = kraus_probabilities(sv, [4, 1], mats)
    from aer_metal.statevector import MetalStateVector as M

    want = []
    for K in mats:
        w = M(6, v.astype(np.complex64))
        w.apply_matrix([4, 1], K)
        want.append(np.linalg.norm(w.to_numpy().astype(complex)) ** 2)
    assert np.allclose(p, want, atol=2e-6)
    assert abs(p.sum() - 1) < 2e-6
