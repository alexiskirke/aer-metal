"""Density matrix on the Metal GPU, after Qiskit Aer's DensityMatrix
(src/simulators/density_matrix/densitymatrix.hpp and densitymatrix_state.hpp).

Original: (C) Copyright IBM 2018-2020, Apache License 2.0. Modified: rewritten in
Python over aer_metal's GPU statevector kernels.

An ``n``-qubit density matrix is stored as a ``2n``-qubit complex64 vector in
column-stacked order, ``rho[r, c]`` at index ``r + c * 2^n`` (Aer's layout and the
``qiskit.quantum_info.SuperOp`` vectorisation). A unitary ``U`` on qubits ``q`` is
``conj(U) (x) U`` on the vector qubits ``q + (q + n)``: for small gates one dense
superoperator matrix, otherwise ``U`` on ``q`` and ``conj(U)`` on ``q + n``
(Aer's ``apply_unitary_threshold_``). A superoperator ``S`` on ``q`` acts on the vector
qubits ``q + (q + n)``.

The class duck-types :class:`MetalStateVector` with *logical* qubit indices, so the
executor's measurement, reset and shot-branching code runs on it unchanged.
"""
from __future__ import annotations

import numpy as np

from .memory import require_gpu, state_bytes
from .ops import _controlled_full
from .statevector import MetalStateVector

# conj(U) (x) U as one dense matrix for gates on <= this many qubits (Aer uses 4;
# on the GPU two k-qubit passes are cheaper than one 2k-qubit pass for k >= 3).
UNITARY_SUPEROP_MAX = 2
DIAG_SUPEROP_MAX = 8       # diagonal kernel handles up to 16 vector qubits
DENSE_MAX = 10             # largest dense matrix the kernels apply


def reset_superop(k: int) -> np.ndarray:
    """Superoperator of the k-qubit reset channel rho -> Tr(rho) |0><0|
    (Aer Linalg::SMatrix::reset): S[0, c*D + c] = 1 (column-stacked)."""
    D = 1 << k
    S = np.zeros((D * D, D * D), dtype=complex)
    S[0, np.arange(D) * (D + 1)] = 1.0
    return S


def unitary_superop(U: np.ndarray) -> np.ndarray:
    """vec(U rho U^dag) = (conj(U) (x) U) vec(rho), column-stacked."""
    U = np.asarray(U, dtype=complex)
    return np.kron(U.conj(), U)


def marginal(diag: np.ndarray, n: int, qubits) -> np.ndarray:
    """Probabilities of ``qubits`` (qubits[0] = LSB of the outcome) from the full
    diagonal of an n-qubit state."""
    qubits = [int(q) for q in qubits]
    if qubits == list(range(n)):
        return np.asarray(diag, dtype=float)
    T = np.asarray(diag, dtype=float).reshape([2] * n)   # axis j <-> qubit n-1-j
    keep = [n - 1 - q for q in reversed(qubits)]          # big-endian over qubits
    others = tuple(a for a in range(n) if a not in keep)
    T = T.sum(axis=others) if others else T
    # remaining axes are in increasing axis order; reorder to `keep`
    order = sorted(keep)
    T = np.transpose(T, [order.index(a) for a in keep])
    return np.ascontiguousarray(T).reshape(-1)


class MetalDensityMatrix:
    """complex64 density matrix of ``num_qubits`` qubits on the Metal GPU."""

    is_density_matrix = True

    def __init__(self, num_qubits: int):
        n = int(num_qubits)
        require_gpu(state_bytes(2 * n), f"a {n}-qubit density matrix")
        self._n = n
        self.vec = MetalStateVector(2 * n)
        self.vec.set_basis(0)

    @property
    def num_qubits(self) -> int:
        return self._n

    def _sq(self, qubits) -> list[int]:
        """Aer superop_qubits: q followed by q + n."""
        q = [int(x) for x in qubits]
        return q + [x + self._n for x in q]

    def _shift(self, qubits) -> list[int]:
        return [int(x) + self._n for x in qubits]

    # -- state -----------------------------------------------------------
    def set_basis(self, k: int = 0) -> None:
        k = int(k)
        self.vec.set_basis(k + (k << self._n))

    def set_density_matrix(self, rho) -> None:
        rho = np.asarray(rho, dtype=np.complex128)
        self.vec.set_state(rho.T.reshape(-1))  # column-stacked

    def set_pure_state(self, psi) -> None:
        psi = np.asarray(psi, dtype=np.complex128).ravel()
        self.vec.set_state(np.kron(psi.conj(), psi))

    def copy_from(self, other: "MetalDensityMatrix") -> None:
        self.vec.copy_from(other.vec)

    def synchronize(self) -> None:
        self.vec.synchronize()

    def view(self) -> np.ndarray:
        """Zero-copy (2^n, 2^n) view of rho (transposed view of the column-stacked
        buffer; valid until the next GPU op)."""
        self.vec.synchronize()
        N = 1 << self._n
        return self.vec.view().reshape(N, N).T

    def to_numpy(self, copy: bool = True) -> np.ndarray:
        rho = self.view()
        return np.array(rho, dtype=np.complex128) if copy else rho

    def diagonal(self) -> np.ndarray:
        """Real diagonal of rho as float64 (strided read of unified memory)."""
        self.vec.synchronize()
        N = 1 << self._n
        return np.real(self.vec.view()[:: N + 1]).astype(np.float64)

    # -- gates (logical qubits) ------------------------------------------
    def apply_matrix(self, qubits, matrix, controls=()) -> None:
        q = [int(x) for x in qubits]
        c = [int(x) for x in controls]
        M = np.asarray(matrix, dtype=complex)
        if not q:  # global phase: cancels in rho
            return
        if len(q) + len(c) <= UNITARY_SUPEROP_MAX:
            full = _controlled_full(M, len(q), len(c))
            self.vec.apply_matrix(self._sq(q + c), unitary_superop(full))
            return
        self.vec.apply_matrix(q, M, c)
        self.vec.apply_matrix(self._shift(q), M.conj(), self._shift(c))

    def apply_diagonal(self, qubits, diag) -> None:
        q = [int(x) for x in qubits]
        d = np.asarray(diag, dtype=complex).ravel()
        if not q:
            return
        if len(q) <= DIAG_SUPEROP_MAX:
            self.vec.apply_diagonal(self._sq(q), np.kron(d.conj(), d))
            return
        self.vec.apply_diagonal(q, d)
        self.vec.apply_diagonal(self._shift(q), d.conj())

    def apply_mcphase(self, qubits, phase: complex) -> None:
        q = [int(x) for x in qubits]
        self.vec.apply_mcphase(q, complex(phase))
        self.vec.apply_mcphase(self._shift(q), complex(np.conj(phase)))

    def apply_mcx(self, controls, target: int) -> None:
        self.vec.apply_mcx([int(c) for c in controls], int(target))
        self.vec.apply_mcx(self._shift(controls), int(target) + self._n)

    def apply_mcy(self, controls, target: int) -> None:
        self.apply_matrix([target], np.array([[0, -1j], [1j, 0]]), controls)

    def apply_mcz(self, controls, target: int) -> None:
        self.apply_mcphase(list(controls) + [target], -1.0)

    def apply_mcu(self, controls, target: int, matrix) -> None:
        self.apply_matrix([target], matrix, controls)

    def apply_mcswap(self, controls, q0: int, q1: int) -> None:
        self.vec.apply_mcswap([int(c) for c in controls], int(q0), int(q1))
        self.vec.apply_mcswap(self._shift(controls), int(q0) + self._n, int(q1) + self._n)

    def apply_permutation(self, qubits, pairs) -> None:
        self.vec.apply_permutation(qubits, pairs)
        self.vec.apply_permutation(self._shift(qubits), pairs)

    def apply_block(self, local, records, data) -> None:
        raise NotImplementedError("cache blocking is not used with the density matrix")

    def apply_superop(self, qubits, S) -> None:
        """Superoperator S (column-stacked, 2k vector qubits) on logical ``qubits``."""
        q = [int(x) for x in qubits]
        if 2 * len(q) > DENSE_MAX:
            raise NotImplementedError(
                f"superoperators on more than {DENSE_MAX // 2} qubits are not supported "
                "by the density matrix method")
        self.vec.apply_matrix(self._sq(q), np.asarray(S, dtype=complex))

    def apply_reset(self, qubits) -> None:
        """Aer DensityMatrix::apply_reset: the reset channel as a superoperator."""
        q = [int(x) for x in qubits]
        for s in range(0, len(q), DENSE_MAX // 2):
            grp = q[s:s + DENSE_MAX // 2]
            self.vec.apply_matrix(self._sq(grp), reset_superop(len(grp)))

    def initialize_component(self, qubits, state) -> None:
        """Targets assumed in |0..0>: rho -> A rho A^dag with A = |v><0| on ``qubits``
        (what the statevector initialize_component does to |psi>)."""
        q = [int(x) for x in qubits]
        v = np.asarray(state, dtype=complex).ravel()
        if sorted(q) == list(range(self._n)):
            # full register: load |v><v| directly (permute v to qubit order first)
            n = self._n
            T = v.reshape([2] * n)  # axis j <-> qubits[n-1-j]
            axes = [n - 1 - q.index(n - 1 - a) for a in range(n)]
            v = np.ascontiguousarray(np.transpose(T, axes)).reshape(-1)
            self.set_pure_state(v)
            return
        if len(q) > DENSE_MAX:
            raise NotImplementedError("initialize on a subset of more than 10 qubits "
                                      "with the density matrix method")
        A = np.zeros((len(v), len(v)), dtype=complex)
        A[:, 0] = v
        self.vec.apply_matrix(q, A)
        self.vec.apply_matrix(self._shift(q), A.conj())

    # -- reductions ------------------------------------------------------
    def probabilities(self, qubits=None) -> np.ndarray:
        if qubits is None:
            qubits = range(self._n)
        return marginal(self.diagonal(), self._n, qubits)

    def norm(self) -> float:
        """Trace of rho (the statevector norm's counterpart)."""
        return float(self.diagonal().sum())

    def trace(self) -> float:
        return self.norm()

    def reduced_density_matrix(self, qubits) -> np.ndarray:
        """complex128 partial trace onto ``qubits`` (qubits[0] = LSB)."""
        n = self._n
        q = [int(x) for x in qubits]
        rho = self.view()
        if q == list(range(n)):
            return np.array(rho, dtype=np.complex128)
        k = len(q)
        T = rho.reshape([2] * (2 * n))  # row axes 0..n-1, col axes n..2n-1 (big-endian)
        keep = [n - 1 - x for x in reversed(q)]
        others = [a for a in range(n) if a not in keep]
        perm = keep + others + [a + n for a in keep] + [a + n for a in others]
        T = np.transpose(T, perm).reshape(1 << k, 1 << (n - k), 1 << k, 1 << (n - k))
        return np.einsum("ajbj->ab", T.astype(np.complex128))

    def expval_pauli(self, x_mask: int, z_mask: int, num_y: int) -> float:
        """Re Tr(i^num_y X^x Z^z rho): sum_r i^ny (-1)^|r & z| rho[r, r ^ x]."""
        n = self._n
        N = 1 << n
        x, z = int(x_mask), int(z_mask)
        self.vec.synchronize()
        v = self.vec.view()
        r = np.arange(N, dtype=np.int64)
        c = r ^ x
        vals = v[r + (c << n)].astype(np.complex128)
        par = np.zeros(N, dtype=np.int64)
        zz = r & z
        while np.any(zz):
            par ^= zz & 1
            zz >>= 1
        sign = 1 - 2 * par
        return float(np.real((1j ** (num_y % 4)) * np.sum(sign * vals)))

    def expval_pauli_label(self, label: str, qubits=None) -> float:
        return MetalStateVector.expval_pauli_label(self, label, qubits)

    def sample_indices(self, rng, shots: int) -> np.ndarray:
        p = self.diagonal()
        p = np.maximum(p, 0.0)
        return rng.choice(len(p), size=shots, p=p / p.sum()).astype(np.uint64)
