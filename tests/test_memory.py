"""M4: large-state memory paths, exercised at small n by faking a full memory."""
import gc

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector, partial_trace

import qiskit_aer  # noqa: F401
from qiskit_aer import AerSimulator

import aer_metal
from aer_metal import MetalSimulator, MetalStateVector, _core, executor, memory
from aer_metal import circuit as circuit_mod
from aer_metal import statevector as statevector_mod

from test_backend import _dynamic_circuit, tvd, tvd_bound


def test_memory_helpers():
    assert memory.physical_memory() >= 8 << 30
    a0 = _core.allocated_bytes()
    sv = MetalStateVector(20)
    assert _core.allocated_bytes() - a0 >= 8 << 20
    assert memory.gpu_states_that_fit(20) >= 1
    del sv
    gc.collect()


def test_metal_state_array_zero_copy():
    qc = QuantumCircuit(5)
    qc.h(0)
    for q in range(4):
        qc.cx(q, q + 1)
    a = aer_metal.metal_state_array(qc)
    gc.collect()  # the wrapper is gone; the array keeps the GPU buffer alive
    assert a.dtype == np.complex64 and not a.flags.writeable
    np.testing.assert_allclose(a[[0, 31]], [2 ** -0.5] * 2, atol=1e-6)
    assert np.count_nonzero(a) == 2


def test_view_survives_wrapper():
    sv = MetalStateVector(4)
    sv.apply_matrix([2], np.array([[0, 1], [1, 0]]))
    v = sv.to_numpy(copy=False)
    del sv
    gc.collect()
    assert v[4] == 1 and np.count_nonzero(v) == 1


def test_host_copy_refused_when_full(monkeypatch):
    for mod in (statevector_mod, circuit_mod):
        monkeypatch.setattr(mod, "require_host", _refuse)
    sv = MetalStateVector(3)
    with pytest.raises(MemoryError, match="copy=False"):
        sv.to_numpy()
    with pytest.raises(MemoryError, match="metal_state_array"):
        aer_metal.metal_statevector(QuantumCircuit(3))


def _refuse(nbytes, what, hint=""):
    raise MemoryError(f"fake full: {what}. {hint}")


def test_gpu_alloc_refused(monkeypatch):
    monkeypatch.setattr(memory, "gpu_free_bytes", lambda: 0)
    with pytest.raises(MemoryError, match="GPU"):
        MetalStateVector(10)


def test_save_statevector_complex64_fallback(monkeypatch):
    """When complex128 doesn't fit but complex64 does, save_statevector is a raw
    complex64 ndarray."""
    qc = random_circuit(6, 5, seed=3)
    want = Statevector(qc).data
    qc.save_statevector()
    n = qc.num_qubits
    monkeypatch.setattr(executor, "host_free_bytes", lambda: memory.state_bytes(n, 16) - 1)
    got = MetalSimulator().run(qc, shots=1).result().data(0)["statevector"]
    assert isinstance(got, np.ndarray) and got.dtype == np.complex64
    np.testing.assert_allclose(got, want, atol=2e-6)


def test_save_statevector_refused_when_nothing_fits(monkeypatch):
    qc = QuantumCircuit(4)
    qc.save_statevector()
    monkeypatch.setattr(executor, "host_free_bytes", lambda: 0)
    monkeypatch.setattr(executor, "require_host", _refuse)
    with pytest.raises(Exception, match="metal_state_array"):
        MetalSimulator().run(qc, shots=1).result()


def test_chunked_density_matrix_and_dict(monkeypatch):
    monkeypatch.setattr(executor, "SCAN_CHUNK", 16)
    qc = random_circuit(7, 6, seed=11)
    qc.save_density_matrix([1, 4, 5], label="rho")
    qc.save_statevector_dict(label="svd")
    d = MetalSimulator().run(qc, shots=1).result().data(0)
    body = qc.copy()
    body.data = [i for i in body.data if not i.operation.name.startswith("save")]
    psi = Statevector(body)
    want = partial_trace(psi, [0, 2, 3, 6]).data
    np.testing.assert_allclose(np.asarray(d["rho"]), want, atol=3e-6)
    full = psi.data
    nz = {hex(i): v for i, v in enumerate(full) if abs(v) > executor.SV_DICT_THRESHOLD}
    assert set(d["svd"]) == set(nz)
    for k, v in nz.items():
        assert abs(d["svd"][k] - v) < 2e-6


@pytest.mark.parametrize("fit", [0, 1])
def test_no_spare_state_per_shot(monkeypatch, fit):
    """fit=0: no second state fits -> every shot re-simulates the prefix in place.
    fit=1: one copy fits -> no branching, per-shot from a copy of the prefix."""
    monkeypatch.setattr(executor, "gpu_states_that_fit", lambda n: fit)
    qc = _dynamic_circuit()
    rm = MetalSimulator().run(qc, shots=3000, seed_simulator=4).result()
    ra = AerSimulator().run(qc, shots=3000, seed_simulator=4).result()
    md = rm.results[0].metadata
    assert "shot_branching" not in md
    assert md["prefix_copy"] is bool(fit)
    assert sum(rm.get_counts().values()) == 3000
    assert tvd(rm.get_counts(), ra.get_counts()) < 2 * tvd_bound(16, 3000)
    np.testing.assert_allclose(rm.data(0)["p"], ra.data(0)["p"], atol=0.04)


def test_no_gpu_buffer_leak():
    """Every entry point runs in an autorelease pool: repeated reductions, big-matrix
    gates (temporary buffers) and copies must not grow the device allocation."""
    sv = MetalStateVector(16)
    other = MetalStateVector(16)
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.normal(size=(128, 128)) + 1j * rng.normal(size=(128, 128)))[0]

    def round_():
        for _ in range(20):
            sv.probabilities([0, 1])
            sv.norm()
            sv.expval_pauli(1, 2, 0)
            sv.apply_matrix(list(range(7)), U)
            other.copy_from(sv)
            sv.sample_indices(rng, 4)
        sv.synchronize()
        other.synchronize()
        gc.collect()

    round_()
    a0 = _core.allocated_bytes()
    round_()
    round_()
    assert _core.allocated_bytes() - a0 < 1 << 20
