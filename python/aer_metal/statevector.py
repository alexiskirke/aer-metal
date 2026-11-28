"""Thin Python wrapper over aer_metal._core.StateVector."""
from __future__ import annotations

import numpy as np

from . import _core
from .memory import require_gpu, require_host, state_bytes


class MetalStateVector:
    """complex64 statevector on the Metal GPU.

    Matrices are row-major numpy arrays acting on ``qubits`` with
    ``qubits[0]`` as the least-significant bit (Qiskit/Aer convention).
    """

    def __init__(self, num_qubits: int, data=None):
        require_gpu(state_bytes(int(num_qubits)), f"a {int(num_qubits)}-qubit state")
        self._sv = _core.StateVector(int(num_qubits))
        if data is not None:
            self.set_state(data)

    @property
    def num_qubits(self) -> int:
        return self._sv.num_qubits

    # -- state -----------------------------------------------------------
    def set_basis(self, k: int = 0) -> None:
        self._sv.set_basis(int(k))

    def set_state(self, data) -> None:
        a = np.asarray(data)
        if a.dtype == np.complex64:
            self._sv.set_state_c64(np.ascontiguousarray(a.ravel()))
        else:
            self._sv.set_state_c128(np.ascontiguousarray(a.ravel(), dtype=np.complex128))

    def to_numpy(self, copy: bool = True) -> np.ndarray:
        """complex64 state. ``copy=False``: zero-copy read-only view of the GPU
        buffer (keeps the buffer alive; contents change with later GPU ops)."""
        if not copy:
            return self.view()
        require_host(state_bytes(self.num_qubits), "a complex64 copy of the state",
                     "Use to_numpy(copy=False) for a zero-copy view.")
        return self._sv.get_state()

    # -- gates -----------------------------------------------------------
    def apply_matrix(self, qubits, matrix, controls=()) -> None:
        m = np.ascontiguousarray(matrix, dtype=np.complex128)
        self._sv.apply_matrix([int(q) for q in qubits], m, [int(c) for c in controls])

    def apply_diagonal(self, qubits, diag) -> None:
        d = np.ascontiguousarray(np.ravel(diag), dtype=np.complex128)
        self._sv.apply_diagonal([int(q) for q in qubits], d)

    def apply_mcphase(self, qubits, phase: complex) -> None:
        self._sv.apply_mcphase([int(q) for q in qubits], complex(phase))

    def apply_mcx(self, controls, target: int) -> None:
        self._sv.apply_mcx([int(c) for c in controls], int(target))

    def apply_mcy(self, controls, target: int) -> None:
        self.apply_matrix([target], np.array([[0, -1j], [1j, 0]]), controls)

    def apply_mcz(self, controls, target: int) -> None:
        self.apply_mcphase(list(controls) + [target], -1.0)

    def apply_mcu(self, controls, target: int, matrix) -> None:
        self.apply_matrix([target], matrix, controls)

    def apply_mcswap(self, controls, q0: int, q1: int) -> None:
        self._sv.apply_mcswap([int(c) for c in controls], int(q0), int(q1))

    def apply_permutation(self, qubits, pairs) -> None:
        self._sv.apply_permutation([int(q) for q in qubits],
                                   [(int(a), int(b)) for a, b in pairs])

    def apply_block(self, local, records, data) -> None:
        """Blocked execution (see blocking.py): records = uint32 (ngates, 32)."""
        self._sv.apply_block([int(q) for q in local],
                             np.ascontiguousarray(records, dtype=np.uint32).ravel(),
                             np.ascontiguousarray(np.ravel(data), dtype=np.complex128))

    def initialize_component(self, qubits, state) -> None:
        s = np.ascontiguousarray(np.ravel(state), dtype=np.complex128)
        self._sv.initialize_component([int(q) for q in qubits], s)

    # -- reductions --------------------------------------------------------
    def probabilities(self, qubits=None) -> np.ndarray:
        if qubits is None:
            qubits = range(self.num_qubits)
        return self._sv.probabilities([int(q) for q in qubits])

    def norm(self) -> float:
        return self._sv.norm()

    def expval_pauli(self, x_mask: int, z_mask: int, num_y: int) -> float:
        """Re <psi| i^num_y X^x Z^z |psi> (masks over all qubits)."""
        return self._sv.expval_pauli(int(x_mask), int(z_mask), int(num_y))

    def expval_pauli_label(self, label: str, qubits=None) -> float:
        """Expectation of a Pauli label (Qiskit order: label[-1] acts on qubits[0])."""
        if qubits is None:
            qubits = range(len(label))
        qubits = list(qubits)
        x = z = ny = 0
        for k, ch in enumerate(reversed(label)):
            b = 1 << qubits[k]
            if ch == "X":
                x |= b
            elif ch == "Z":
                z |= b
            elif ch == "Y":
                x |= b
                z |= b
                ny += 1
            elif ch != "I":
                raise ValueError(f"bad Pauli character {ch!r}")
        return self.expval_pauli(x, z, ny)

    def sample_indices(self, rng, shots: int) -> np.ndarray:
        """``shots`` basis-state indices sampled from |psi|^2 (random order)."""
        r = np.sort(rng.random(shots))
        idx = np.asarray(self._sv.sample_sorted(r.tolist()), dtype=np.uint64)
        rng.shuffle(idx)
        return idx

    def copy_from(self, other: "MetalStateVector") -> None:
        self._sv.copy_from(other._sv)

    def view(self) -> np.ndarray:
        """Zero-copy read-only view of the state (valid until the next GPU op)."""
        return self._sv.state_view()

    def synchronize(self) -> None:
        self._sv.synchronize()
