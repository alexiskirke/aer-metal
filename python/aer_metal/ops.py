"""Lowered operation list: what the executor runs on the GPU.

A Qiskit circuit is lowered (``lower_circuit``) into a flat list of ``Op``s on
global qubit / clbit indices. Unitary ops come from the gate dispatch in
``circuit.apply_instruction`` (run against an ``OpRecorder`` instead of a
state); non-unitary instructions (measure, reset, save_*, control flow, store)
become their own kinds. The fusion pass (``fusion.py``) rewrites runs of
unitary ops into dense matrices, like Aer's Transpile::Fusion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

# Kinds whose ops are unitary and can be fused / applied directly.
UNITARY_KINDS = {"mat", "diag", "mcphase", "mcx", "swap", "perm", "gphase", "block"}
# Kinds the fusion pass may merge ("block" ops are made after fusion).
FUSIBLE_KINDS = UNITARY_KINDS - {"block"}


@dataclass
class Op:
    kind: str
    qubits: list = field(default_factory=list)
    data: Any = None
    controls: list = field(default_factory=list)
    clbits: list = field(default_factory=list)
    name: str = ""

    @cached_property
    def all_qubits(self) -> list:
        """Every qubit the op touches (targets first, then controls).
        Cached: ops are not mutated after creation (do not modify the result)."""
        return list(self.qubits) + list(self.controls)

    def matrix(self) -> np.ndarray:
        """Dense matrix on ``all_qubits`` (qubit 0 of that list = LSB)."""
        k = self.kind
        if k == "gphase":
            return np.array([[self.data]], dtype=complex)
        if k == "diag":
            return np.diag(np.asarray(self.data, dtype=complex))
        if k == "mcphase":
            d = np.ones(1 << len(self.qubits), dtype=complex)
            d[-1] = self.data
            return np.diag(d)
        if k == "mcx":
            # qubits = [target], controls = [...]
            base = np.array([[0, 1], [1, 0]], dtype=complex)
            return _controlled_full(base, 1, len(self.controls))
        if k == "swap":
            base = np.eye(4, dtype=complex)[[0, 2, 1, 3]]
            return _controlled_full(base, 2, len(self.controls))
        if k == "mat":
            m = np.asarray(self.data, dtype=complex)
            return _controlled_full(m, len(self.qubits), len(self.controls))
        if k == "perm":
            D = 1 << len(self.qubits)
            idx = np.arange(D)
            for a, b in self.data:
                idx[a], idx[b] = idx[b], idx[a]
            # amplitude at a <-> b: out[i] = in[idx[i]]
            m = np.zeros((D, D), dtype=complex)
            m[np.arange(D), idx] = 1
            return m
        raise ValueError(f"op kind {k} has no matrix")

    def is_diagonal(self) -> bool:
        return self.kind in ("diag", "mcphase", "gphase")


def _controlled_full(m: np.ndarray, nt: int, nc: int) -> np.ndarray:
    """Matrix on targets (low bits) + controls (high bits): m when all controls are 1."""
    if nc == 0:
        return m
    D = 1 << (nt + nc)
    full = np.eye(D, dtype=complex)
    off = ((1 << nc) - 1) << nt
    rows = off + np.arange(1 << nt)
    full[np.ix_(rows, rows)] = m
    return full


class OpRecorder:
    """Duck-types MetalStateVector's gate methods, recording Ops instead."""

    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits
        self.ops: list[Op] = []

    def apply_matrix(self, qubits, matrix, controls=()):
        q = [int(x) for x in qubits]
        if not q:
            self.ops.append(Op("gphase", [], complex(np.asarray(matrix).ravel()[0])))
            return
        self.ops.append(Op("mat", q, np.asarray(matrix, dtype=complex),
                           [int(c) for c in controls]))

    def apply_diagonal(self, qubits, diag):
        q = [int(x) for x in qubits]
        d = np.asarray(diag, dtype=complex).ravel()
        if not q:
            self.ops.append(Op("gphase", [], complex(d[0])))
            return
        self.ops.append(Op("diag", q, d))

    def apply_mcphase(self, qubits, phase):
        self.ops.append(Op("mcphase", [int(x) for x in qubits], complex(phase)))

    def apply_mcx(self, controls, target):
        self.ops.append(Op("mcx", [int(target)], None, [int(c) for c in controls]))

    def apply_mcy(self, controls, target):
        self.apply_matrix([target], np.array([[0, -1j], [1j, 0]]), controls)

    def apply_mcz(self, controls, target):
        self.apply_mcphase(list(controls) + [target], -1.0)

    def apply_mcu(self, controls, target, matrix):
        self.apply_matrix([target], matrix, controls)

    def apply_mcswap(self, controls, q0, q1):
        self.ops.append(Op("swap", [int(q0), int(q1)], None, [int(c) for c in controls]))

    def apply_permutation(self, qubits, pairs):
        self.ops.append(Op("perm", [int(x) for x in qubits], [(int(a), int(b)) for a, b in pairs]))

    def set_basis(self, k=0):
        raise NotImplementedError("set_basis is not a recordable op")

    def initialize_component(self, qubits, state):
        raise NotImplementedError("use lower_circuit for initialize")


def apply_op(sv, op: Op) -> None:
    """Apply a unitary/deterministic Op to a MetalStateVector."""
    k = op.kind
    if k == "mat":
        sv.apply_matrix(op.qubits, op.data, op.controls)
    elif k == "diag":
        sv.apply_diagonal(op.qubits, op.data)
    elif k == "mcphase":
        sv.apply_mcphase(op.qubits, op.data)
    elif k == "mcx":
        sv.apply_mcx(op.controls, op.qubits[0])
    elif k == "swap":
        sv.apply_mcswap(op.controls, op.qubits[0], op.qubits[1])
    elif k == "perm":
        sv.apply_permutation(op.qubits, op.data)
    elif k == "gphase":
        sv.apply_diagonal([], [op.data])
    elif k == "block":
        sv.apply_block(op.data["local"], op.data["records"], op.data["data"])
    elif k == "init":  # full-register initialize: |0..0> then load
        sv.set_basis(0)
        sv.initialize_component(op.qubits, op.data)
    elif k == "barrier":
        pass
    else:
        raise ValueError(f"apply_op: {k} is not a unitary op")
