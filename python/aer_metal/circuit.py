"""Apply a (measurement-free) Qiskit circuit to a MetalStateVector.

Gate dispatch mirrors Aer's statevector State::apply_gate: multi-controlled
X/Z/phase/swap gates use the dedicated kernels, diagonal gates use the
diagonal kernel, everything else is applied as a dense (optionally
controlled) matrix.
"""
from __future__ import annotations

import cmath

import numpy as np
from qiskit.circuit import ControlledGate, Gate, QuantumCircuit

from .memory import require_host, state_bytes
from .statevector import MetalStateVector

_X_LIKE = {"x", "cx", "ccx", "mcx", "c3x", "c4x", "mcx_gray", "mcx_recursive", "mcx_vchain"}
_SKIP = {"barrier", "delay", "id"}


def _phase_of(gate) -> complex | None:
    """Phase for gates equal to diag(1, ..., 1, e^{i phi}) on their qubits."""
    name = gate.name
    if name in ("z", "cz", "ccz", "mcz"):
        return -1.0
    if name == "s":
        return 1j
    if name == "sdg":
        return -1j
    if name == "t":
        return cmath.exp(1j * np.pi / 4)
    if name == "tdg":
        return cmath.exp(-1j * np.pi / 4)
    if name in ("p", "u1", "cp", "cu1", "mcphase", "mcp", "mcu1"):
        return cmath.exp(1j * float(gate.params[0]))
    return None


def _vector_param(op):
    """Amplitude vector of an initialize/state_preparation, or None for label/int forms."""
    params = op.params
    if len(params) == 1 and isinstance(params[0], (str, int)) and not isinstance(params[0], bool):
        return None
    if any(isinstance(p, str) for p in params):
        return None
    return np.asarray(params, dtype=complex)


def apply_instruction(sv: MetalStateVector, op, qubits: list[int]) -> None:
    name = op.name
    if name in _SKIP:
        return
    if name == "global_phase":
        sv.apply_diagonal([], [cmath.exp(1j * float(op.params[0]))])
        return
    if name in ("measure", "reset"):
        raise NotImplementedError(f"{name} is handled by the backend, not apply_circuit")
    if name == "initialize":
        vec = _vector_param(op)
        if vec is None or len(qubits) != sv.num_qubits:
            raise NotImplementedError(
                "initialize on a subset of qubits needs reset; handled by the backend")
        sv.set_basis(0)
        sv.initialize_component(qubits, vec)
        return
    if getattr(op, "condition", None):
        raise NotImplementedError("classically conditioned gates are handled by the backend")

    if isinstance(op, ControlledGate):
        nc = op.num_ctrl_qubits
        ctrl, tgt = qubits[:nc], qubits[nc:]
        cs = op.ctrl_state
        flips = [ctrl[i] for i in range(nc) if not (cs >> i) & 1]
        for q in flips:
            sv.apply_mcx([], q)
        _apply_controlled(sv, op, ctrl, tgt)
        for q in flips:
            sv.apply_mcx([], q)
        return

    if name in _X_LIKE:
        sv.apply_mcx(qubits[:-1], qubits[-1])
        return
    if name == "swap":
        sv.apply_mcswap([], qubits[0], qubits[1])
        return
    ph = _phase_of(op)
    if ph is not None:
        sv.apply_mcphase(qubits, ph)
        return
    if name == "diagonal":
        sv.apply_diagonal(qubits, np.asarray(op.params, dtype=complex))
        return
    if name == "rz":
        lam = float(op.params[0])
        sv.apply_diagonal(qubits, [cmath.exp(-0.5j * lam), cmath.exp(0.5j * lam)])
        return
    if name == "rzz":
        t = float(op.params[0])
        a, b = cmath.exp(-0.5j * t), cmath.exp(0.5j * t)
        sv.apply_diagonal(qubits, [a, b, b, a])
        return
    _apply_dense(sv, op, qubits)


def _apply_controlled(sv, op: ControlledGate, ctrl, tgt):
    base = op.base_gate
    bname = base.name
    if bname == "x":
        sv.apply_mcx(ctrl, tgt[0])
        return
    if bname == "swap":
        sv.apply_mcswap(ctrl, tgt[0], tgt[1])
        return
    ph = _phase_of(base)
    if ph is not None and len(tgt) == 1:
        sv.apply_mcphase(list(ctrl) + list(tgt), ph)
        return
    mat = _controlled_block(op, len(ctrl), len(tgt))
    if mat is not None:
        sv.apply_matrix(tgt, mat, ctrl)
        return
    _apply_dense(sv, op, list(ctrl) + list(tgt))


# Base gates whose matrix is exactly the controlled block (no extra phases).
_SAFE_BASES = {"x", "y", "z", "h", "p", "u1", "u2", "u3", "rx", "ry", "rz", "sx", "sxdg",
               "s", "sdg", "t", "tdg", "swap", "unitary"}


def _controlled_block(op: ControlledGate, nc: int, nt: int):
    """Target-space matrix applied when all controls are in ``op.ctrl_state``."""
    if nt > 10:
        return None
    if op.base_gate.name in _SAFE_BASES:
        try:
            return op.base_gate.to_matrix()
        except Exception:
            pass
    if nc + nt <= 12:
        try:
            full = op.to_matrix()
        except Exception:
            return None
        cs = op.ctrl_state
        idx = [cs + (j << nc) for j in range(1 << nt)]
        return full[np.ix_(idx, idx)]
    return None


def _apply_dense(sv, op, qubits):
    k = len(qubits)
    mat = None
    if k <= 10:
        try:
            mat = op.to_matrix()
        except Exception:
            mat = None
    if mat is not None:
        sv.apply_matrix(qubits, mat)
        return
    defn = getattr(op, "definition", None)
    if defn is None:
        raise NotImplementedError(f"cannot apply {op.name} on {k} qubits")
    apply_circuit(sv, defn, qubits)


def apply_circuit(sv: MetalStateVector, qc: QuantumCircuit, qubit_map=None) -> None:
    """Apply every instruction of ``qc``; ``qubit_map`` maps qc qubits -> sv qubits."""
    if qubit_map is None:
        qubit_map = list(range(qc.num_qubits))
    if qc.global_phase:
        gp = float(qc.global_phase)
        if gp:
            sv.apply_diagonal([], [cmath.exp(1j * gp)])
    for inst in qc.data:
        qs = [qubit_map[qc.find_bit(q).index] for q in inst.qubits]
        apply_instruction(sv, inst.operation, qs)


def metal_statevector(qc: QuantumCircuit):
    """Simulate a measurement-free circuit on the GPU; return a qiskit Statevector."""
    from qiskit.quantum_info import Statevector

    sv = MetalStateVector(qc.num_qubits)
    apply_circuit(sv, qc)
    require_host(state_bytes(qc.num_qubits, 16), "a complex128 qiskit Statevector",
                 "Use metal_state_array(qc) for a zero-copy complex64 array instead.")
    return Statevector(np.asarray(sv.view(), dtype=np.complex128))


def metal_state_array(qc: QuantumCircuit) -> np.ndarray:
    """Simulate a measurement-free circuit; return the final state as a read-only
    complex64 numpy array backed by the GPU buffer (no copy: works up to the
    largest state that fits, e.g. 33 qubits = 64 GiB)."""
    sv = MetalStateVector(qc.num_qubits)
    apply_circuit(sv, qc)
    return sv.view()
