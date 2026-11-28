"""HHL correctness test: a small linear-system solver circuit, MetalSimulator vs
AerSimulator vs the classical solution A^-1 b.

Register layout (little endian, qubit 0 first):
    b register  : qubits 0 .. nb-1        (holds |b>, then |x>)
    clock       : qubits nb .. nb+nc-1    (phase estimation register)
    ancilla     : qubit nb+nc              (|1> flags a successful inversion)

The circuit is: StatePreparation(b) -> QPE(e^{iAt}) -> controlled Ry on the
ancilla (angle 2 arcsin(C / lambda_k) for every clock value k) -> inverse QPE.
Post-selecting ancilla = 1 leaves the b register in C A^-1 |b> (exactly so when
every eigenvalue lambda of A gives an integer clock value lambda t 2^nc / 2pi).
"""
import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import QFTGate, RYGate, StatePreparation, UnitaryGate
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

import qiskit_aer  # noqa: F401  (adds save_* methods to QuantumCircuit)
from qiskit_aer import AerSimulator

from aer_metal import MetalSimulator, metal_statevector

SHOTS = 20000


def hermitian_with_spectrum(eigs, seed):
    """Random complex Hermitian matrix with the given eigenvalues."""
    rng = np.random.default_rng(seed)
    d = len(eigs)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    q = q * (np.diag(r) / np.abs(np.diag(r)))
    return q @ np.diag(eigs) @ q.conj().T


def hhl_circuit(A, b, nc, t, C, measure=False):
    d = A.shape[0]
    nb = int(np.log2(d))
    assert 2 ** nb == d
    breg = QuantumRegister(nb, "b")
    clock = QuantumRegister(nc, "c")
    anc = QuantumRegister(1, "a")

    qpe = QuantumCircuit(breg, clock, name="qpe")
    qpe.h(clock)
    for j in range(nc):
        u = UnitaryGate(expm(1j * A * t * 2 ** j), label=f"U^{2 ** j}")
        qpe.append(u.control(1, annotated=False), [clock[j], *breg])
    qpe.append(QFTGate(nc).inverse(), clock)

    qc = QuantumCircuit(breg, clock, anc)
    qc.append(StatePreparation(b / np.linalg.norm(b)), breg)
    qc.compose(qpe, qubits=[*breg, *clock], inplace=True)
    for k in range(1, 2 ** nc):
        lam = 2 * np.pi * k / (2 ** nc * t)
        ratio = min(1.0, C / lam)
        qc.append(RYGate(2 * np.arcsin(ratio)).control(nc, ctrl_state=k, annotated=True), [*clock, anc[0]])
    qc.compose(qpe.inverse(), qubits=[*breg, *clock], inplace=True)
    if measure:
        cr_a = ClassicalRegister(1, "ca")
        cr_b = ClassicalRegister(nb, "cb")
        qc.add_register(cr_a, cr_b)
        qc.measure(anc[0], cr_a[0])
        qc.measure(breg, cr_b)
    return qc


def postselect(psi, nb, nc):
    """b-register amplitudes with ancilla = 1 and clock = 0, and the success
    probability P(ancilla = 1)."""
    psi = np.asarray(psi).reshape(2, 2 ** nc, 2 ** nb)  # [anc, clock, b]
    p_success = float(np.sum(np.abs(psi[1]) ** 2))
    return psi[1, 0, :], p_success


def fidelity(u, v):
    u = np.asarray(u, dtype=complex)
    v = np.asarray(v, dtype=complex)
    return abs(np.vdot(u, v)) ** 2 / (np.vdot(u, u).real * np.vdot(v, v).real)


def aer_statevector(qc):
    q = qc.copy()
    q.save_statevector()
    sim = AerSimulator(method="statevector")
    res = sim.run(transpile(q, sim), shots=1).result()
    return np.asarray(res.get_statevector())


def metal_sv_backend(qc, **opts):
    q = qc.copy()
    q.save_statevector()
    res = MetalSimulator().run(q, shots=1, **opts).result()
    return np.asarray(res.get_statevector())


# Exact cases: lambda t 2^nc / (2 pi) is an integer for every eigenvalue.
#  2x2: A = [[1, -1/3], [-1/3, 1]], eigenvalues 2/3, 4/3; t = 3 pi / 4, nc = 4 -> k = 4, 8.
#  4x4: eigenvalues 1, 2, 3, 4 (random eigenbasis); t = 2 pi / 8, nc = 4 -> k = 2, 4, 6, 8.
A2 = np.array([[1.0, -1 / 3], [-1 / 3, 1.0]])
CASES = {
    "2x2": dict(A=A2, b=np.array([1.0, 2.0]), nc=4, t=3 * np.pi / 4, C=2 / 3),
    "4x4": dict(A=hermitian_with_spectrum([1.0, 2.0, 3.0, 4.0], seed=11),
                b=np.array([1.0, -0.5, 0.25j, 2.0]), nc=4, t=2 * np.pi / 8, C=1.0),
}


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request):
    c = CASES[request.param]
    qc = hhl_circuit(c["A"], c["b"], c["nc"], c["t"], c["C"])
    nb = int(np.log2(c["A"].shape[0]))
    x = np.linalg.solve(c["A"], c["b"] / np.linalg.norm(c["b"]))
    return dict(c, qc=qc, nb=nb, x=x, aer=aer_statevector(qc))


def test_hhl_statevector_vs_aer(case):
    qc = case["qc"]
    for psi in (metal_statevector(qc).data,
                metal_sv_backend(qc),
                metal_sv_backend(qc, blocking_enable=False, fusion_enable=False)):
        assert fidelity(psi, case["aer"]) > 1 - 1e-5
        assert np.max(np.abs(psi - case["aer"])) < 1e-5   # same global phase


def test_hhl_statevector_vs_reference_qiskit(case):
    ref = Statevector(case["qc"]).data
    psi = metal_statevector(case["qc"]).data
    assert np.max(np.abs(psi - ref)) < 1e-5


def test_hhl_solution_vs_classical(case):
    psi = metal_statevector(case["qc"]).data
    x_q, p_success = postselect(psi, case["nb"], case["nc"])
    # Exact phase estimation: the clock register returns to |0> on success.
    assert abs(np.vdot(x_q, x_q).real - p_success) < 1e-5
    # Post-selected state = C A^-1 |b> (including its norm and phase).
    expected = case["C"] * case["x"]
    assert fidelity(x_q, expected) > 1 - 1e-5
    assert np.max(np.abs(x_q - expected)) < 1e-5
    assert abs(p_success - np.linalg.norm(expected) ** 2) < 1e-5


def test_hhl_postselected_counts(case):
    c = case
    qc = hhl_circuit(c["A"], c["b"], c["nc"], c["t"], c["C"], measure=True)
    nb = c["nb"]
    metal_counts = MetalSimulator().run(qc, shots=SHOTS, seed_simulator=3).result().get_counts()
    aer = AerSimulator(method="statevector")
    aer_counts = aer.run(transpile(qc, aer), shots=SHOTS, seed_simulator=5).result().get_counts()

    def split(counts):
        # key "cb ca" (registers in reverse order of addition)
        ok = {}
        n_ok = 0
        for key, v in counts.items():
            cb, ca = key.split()
            if ca == "1":
                ok[int(cb, 2)] = ok.get(int(cb, 2), 0) + v
                n_ok += v
        return ok, n_ok / sum(counts.values())

    m_ok, m_rate = split(metal_counts)
    a_ok, a_rate = split(aer_counts)
    expected = c["C"] * c["x"]
    p_exp = np.abs(expected) ** 2
    rate_exp = float(p_exp.sum())
    sigma = np.sqrt(rate_exp * (1 - rate_exp) / SHOTS)
    assert abs(m_rate - rate_exp) < 5 * sigma + 1e-3
    assert abs(m_rate - a_rate) < 7 * sigma + 1e-3

    n_ok = sum(m_ok.values())
    dist = p_exp / rate_exp
    tvd_exact = 0.5 * sum(abs(m_ok.get(i, 0) / n_ok - dist[i]) for i in range(2 ** nb))
    na = sum(a_ok.values())
    tvd_aer = 0.5 * sum(abs(m_ok.get(i, 0) / n_ok - a_ok.get(i, 0) / na) for i in range(2 ** nb))
    bound = 1.5 * np.sqrt(2 ** nb / n_ok) + 0.005
    assert tvd_exact < bound
    assert tvd_aer < 2 * bound


def test_hhl_inexact_eigenvalues_vs_aer():
    """Eigenvalues that the clock cannot represent exactly: no closed form, so
    compare with Aer, and check the solution is still close to A^-1 b."""
    A = hermitian_with_spectrum([0.9, 1.7, 2.6, 3.3], seed=5)
    b = np.array([0.3, 1.0, -0.7, 0.2])
    nc, t, C = 6, 2 * np.pi / 4, 0.8
    qc = hhl_circuit(A, b, nc, t, C)
    psi = metal_statevector(qc).data
    ref = aer_statevector(qc)
    assert fidelity(psi, ref) > 1 - 1e-5
    assert np.max(np.abs(psi - ref)) < 1e-5
    x_q, _ = postselect(psi, 2, nc)
    x = np.linalg.solve(A, b / np.linalg.norm(b))
    assert fidelity(x_q, x) > 0.999   # measured 0.99997
