"""Gate fusion: port of Qiskit Aer's Transpile::Fusion (src/transpile/fusion.hpp).

Original: (C) Copyright IBM 2018-2020, Apache License 2.0. Modified: rewritten
in Python/numpy over aer_metal.ops.Op lists; only the unitary FusionMethod.

Passes, in Aer's order: NQubitFusion<1>, NQubitFusion<2>, CostBasedFusion
(Aer's DiagonalFusion pass is not ported yet). Fusion is applied only when the
circuit has more than ``threshold`` qubits (Aer default 14) and fuses into
dense matrices of at most ``max_qubit`` (default 5) qubits.

One deliberate difference: Aer's Fusion::optimize_circuit never includes the
last op of the circuit in a fusion window (``op_idx == ops_end - 1`` closes
the window *before* it); here the last op is fused like any other.
"""
from __future__ import annotations

import math
from functools import lru_cache
from dataclasses import dataclass

import numpy as np

from .ops import FUSIBLE_KINDS, Op


@dataclass
class FusionConfig:
    enable: bool = True
    threshold: int = 14
    max_qubit: int = 5
    cost_factor: float = 1.8
    # Aer SuperOpFusion (density matrix with superop/reset ops): superoperators
    # are fused with the unitaries around them into one superoperator.
    superop: bool = False


_KINDS = FUSIBLE_KINDS


def _can_apply(op: Op, max_qubits: int) -> bool:
    return op.kind in _KINDS and len(op.all_qubits) <= max_qubits


def _can_ignore(op: Op) -> bool:
    return op.kind == "barrier"


@lru_cache(maxsize=4096)
def _embedding(k: int, pos: tuple):
    """Index arrays to embed an m-qubit matrix acting on local positions ``pos``
    into 2^k x 2^k: full = M[sub[:, None], sub[None, :]] * same."""
    D = 1 << k
    idx = np.arange(D)
    sub = np.zeros(D, dtype=np.int64)
    for b, p in enumerate(pos):
        sub |= ((idx >> p) & 1) << b
    pmask = sum(1 << p for p in pos)
    rest = idx & ~pmask
    same = rest[:, None] == rest[None, :]
    return sub, same


def _apply_local(U: np.ndarray, mat: np.ndarray, pos: list[int], k: int) -> np.ndarray:
    """U <- (mat acting on local qubit positions ``pos``) @ U, U is 2^k x 2^k."""
    if not pos:
        return mat[0, 0] * U
    if len(pos) == k and list(pos) == list(range(k)):
        return mat @ U
    sub, same = _embedding(k, tuple(pos))
    full = np.where(same, mat[sub[:, None], sub[None, :]], 0)
    return full @ U


def _fuse_superop(ops: list[Op], qset: list[int]) -> Op:
    """SuperOpFusion::generate_operation_internal: the group's superoperator on
    ``qset`` (column-stacked: local qubit i at position i (rows) and i + k (columns))."""
    k = len(qset)
    local = {q: i for i, q in enumerate(qset)}
    S = np.eye(1 << (2 * k), dtype=complex)
    for op in ops:
        pos = [local[q] for q in op.all_qubits]
        pos2 = pos + [p + k for p in pos]
        if op.kind == "superop":
            S = _apply_local(S, np.asarray(op.data, dtype=complex), pos2, 2 * k)
        else:
            M = op.matrix()
            if not pos:  # global phase cancels in rho
                continue
            S = _apply_local(S, np.kron(M.conj(), M), pos2, 2 * k)
    return Op("superop", qset, S, name="fusion")


def fuse_ops(ops: list[Op]) -> Op:
    """FusionMethod::generate_operation for unitaries: one dense 'mat' op
    (one 'superop' op if the group holds a superoperator)."""
    qset = sorted({q for op in ops for q in op.all_qubits})
    k = len(qset)
    local = {q: i for i, q in enumerate(qset)}
    if any(op.kind == "superop" for op in ops):
        return _fuse_superop(ops, qset)
    if all(op.is_diagonal() for op in ops):
        d = np.ones(1 << k, dtype=complex)
        idx = np.arange(1 << k)
        for op in ops:
            md = np.diag(op.matrix())
            sub = np.zeros(1 << k, dtype=np.int64)
            for b, q in enumerate(op.all_qubits):
                sub |= ((idx >> local[q]) & 1) << b
            d *= md[sub]
        return Op("diag", qset, d, name="fusion")
    U = np.eye(1 << k, dtype=complex)
    for op in ops:
        U = _apply_local(U, op.matrix(), [local[q] for q in op.all_qubits], k)
    return Op("mat", qset, U, name="fusion")


def _allocate(ops: list, idx: int, idxs: list[int]) -> None:
    fused = fuse_ops([ops[i] for i in idxs])
    for i in idxs:
        ops[i] = None
    ops[idx] = fused


class NQubitFusion:
    def __init__(self, n: int):
        self.n = n

    @staticmethod
    def _exclude_escaped(fq: list, op: Op) -> bool:
        if all(q in fq for q in op.all_qubits):
            return False
        for q in op.all_qubits:
            if q in fq:
                fq.remove(q)
        return True

    def aggregate(self, ops, start, end, max_q) -> bool:
        """Same result as Aer's NQubitFusion::aggregate_operations, but the scans
        visit only ops that share a qubit with the window (per-qubit index
        lists) instead of every op in between. Zero-qubit ops (global phases),
        which Aer would absorb, are left in place (they commute)."""
        import bisect

        byq: dict = {}
        stops = []  # ops the scan cannot cross (barriers inside the range)
        for i in range(start, end):
            op = ops[i]
            if op is None:
                continue
            if not _can_apply(op, max_q):
                stops.append(i)
                continue
            for q in op.all_qubits:
                byq.setdefault(q, []).append(i)

        def scan(i, qs, backward):
            k = bisect.bisect_left(stops, i)
            limit = (stops[k - 1] if k > 0 else start - 1) if backward else (
                stops[k] if k < len(stops) else end)
            fq = set(qs)
            ptr = {}
            for q in fq:
                lst = byq[q]
                p = bisect.bisect_left(lst, i)
                ptr[q] = p - 1 if backward else p + 1
            out = []
            while fq:
                j = None
                for q in fq:
                    lst, p = byq[q], ptr[q]
                    if backward:
                        while p >= 0 and ops[lst[p]] is None:
                            p -= 1
                        ptr[q] = p
                        if p >= 0 and lst[p] > limit and (j is None or lst[p] > j):
                            j = lst[p]
                    else:
                        while p < len(lst) and ops[lst[p]] is None:
                            p += 1
                        ptr[q] = p
                        if p < len(lst) and lst[p] < limit and (j is None or lst[p] < j):
                            j = lst[p]
                if j is None:
                    break
                t = ops[j]
                tq = t.all_qubits
                if all(q in fq for q in tq):
                    out.append(j)
                else:
                    fq.difference_update(tq)
                for q in tq:
                    if q in ptr:
                        ptr[q] += -1 if backward else 1
            return out

        fused = False
        for i in range(start, end):
            op = ops[i]
            if op is None or not _can_apply(op, max_q):
                continue
            if len(op.all_qubits) != self.n:
                continue
            back = scan(i, op.all_qubits, True)
            fwd = scan(i, op.all_qubits, False)
            if not back and not fwd:
                continue
            idxs = back[::-1] + [i] + fwd
            _allocate(ops, i, idxs)
            fused = True
            # the fused op at i keeps i's qubit set; absorbed indices are None now
        return fused


class CostBasedFusion:
    def __init__(self, cost_factor: float = 1.8):
        self.cost_factor = cost_factor

    def _estimate_cost(self, ops, frm, until) -> float:
        qs = set()
        diagonal = True
        for i in range(frm, until + 1):
            op = ops[i]
            if op is None:
                continue
            qs.update(op.all_qubits)
            diagonal &= op.is_diagonal()
        if diagonal:
            return 1.0
        # Aer's non-AVX2 cost model (the one it uses on arm64).
        return math.pow(self.cost_factor, max(len(qs) - 1, 1))

    def aggregate(self, ops, start, end, max_q) -> bool:
        if end - start < 2:
            return False
        cf = self.cost_factor

        def unit(op):
            return 0.0 if (op is None or _can_ignore(op)) else cf

        costs = [unit(ops[start])]
        fusion_to = [start]
        applied = False
        for i in range(start + 1, end):
            fusion_to.append(i)
            costs.append(costs[i - start - 1] + unit(ops[i]))
            for num_fusion in range(2, max_q + 1):
                fq = set(ops[i].all_qubits) if ops[i] is not None else set()
                for j in range(i - 1, start - 1, -1):
                    if ops[j] is not None:
                        fq.update(ops[j].all_qubits)
                    if len(fq) > num_fusion:
                        break
                    est = self._estimate_cost(ops, j, i) + (
                        0.0 if j <= start else costs[j - 1 - start])
                    if est <= costs[i - start]:
                        costs[i - start] = est
                        fusion_to[i - start] = j
                        applied = True
        if not applied:
            return False
        i = end - 1
        while i >= start:
            to = fusion_to[i - start]
            if to != i:
                # barriers inside the window stay where they are (no matrix)
                idxs = [j for j in range(to, i + 1)
                        if ops[j] is not None and not _can_ignore(ops[j])]
                if len(idxs) > 1:
                    _allocate(ops, i, idxs)
                elif len(idxs) == 1 and idxs[0] != i:
                    ops[i], ops[idxs[0]] = ops[idxs[0]], None
            i = to - 1
        return True


def _fold_global_phases(ops: list, max_q: int) -> list:
    """Multiply each global-phase op into the next uncontrolled dense/diagonal op
    (else the previous one), not crossing non-unitary ops, so it does not cost
    its own pass. A global phase commutes with every unitary."""
    out = list(ops)

    def target(i, rng):
        for j in rng:
            t = out[j]
            if t is None or _can_ignore(t):
                continue
            if t.kind not in FUSIBLE_KINDS:  # measure / save / control flow ...
                return None
            if t.kind == "diag" or (t.kind == "mat" and not t.controls):
                return j
        return None

    for i, op in enumerate(out):
        if op is None or op.kind != "gphase":
            continue
        j = target(i, range(i + 1, len(out)))
        if j is None:
            j = target(i, range(i - 1, -1, -1))
        if j is None:
            continue
        t = out[j]
        out[j] = Op(t.kind, list(t.qubits), np.asarray(t.data, dtype=complex) * op.data,
                    [], name=t.name)
        out[i] = None
    return [op for op in out if op is not None]


def fuse_circuit(ops: list[Op], num_qubits: int, cfg: FusionConfig) -> list[Op]:
    """Aer's Fusion::optimize_circuit on a flat op list."""
    global _KINDS
    if not cfg.enable or num_qubits <= cfg.threshold or len(ops) < 2:
        return ops
    _KINDS = FUSIBLE_KINDS | {"superop"} if cfg.superop else FUSIBLE_KINDS
    try:
        return _fuse_circuit(ops, num_qubits, cfg)
    finally:
        _KINDS = FUSIBLE_KINDS


def _fuse_circuit(ops: list[Op], num_qubits: int, cfg: FusionConfig) -> list[Op]:
    max_q = min(cfg.max_qubit, num_qubits)
    work: list = _fold_global_phases(list(ops), max_q)
    for fuser in (NQubitFusion(1), NQubitFusion(2), CostBasedFusion(cfg.cost_factor)):
        start = 0
        n = len(work)
        for i in range(n):
            op = work[i]
            if op is not None and _can_ignore(op):
                continue
            fusible = op is None or _can_apply(op, max_q)
            if not fusible:
                fuser.aggregate(work, start, i, max_q)
                start = i + 1
            elif i == n - 1:
                fuser.aggregate(work, start, n, max_q)
        work = [op for op in work if op is not None]
    return work
