"""Cache blocking in GPU threadgroup memory.

Groups consecutive unitary ops into "block" ops. A block names B <= 12 local
qubits; the GPU kernel ``block_apply`` loads every 2^B-amplitude block
spanned by them into threadgroup memory, applies all of the block's ops there
and writes it back: one pass over the state instead of one per op.

An op fits a block when its *targets* are local. Its controls, and the bits
of diagonal / phase ops, may be on any qubit, because non-local bits are
constant inside a block. The idea follows Qiskit Aer's cache blocking
(``src/transpile/cacheblocking.hpp``: make gates chunk-local, then run them
per chunk). Here the chunk is a threadgroup's memory and no swaps are
inserted. Ops are grouped greedily in program order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ops import Op

BREC = 32
MAX_BITS = 12
MAX_BLOCK_TARGETS = 4
_NONLOCAL = 0x100


@dataclass
class BlockConfig:
    enable: bool = True
    threshold: int = 0      # apply only when num_qubits > threshold
    max_bits: int = MAX_BITS
    min_ops: int = 2        # smaller groups run as plain ops


def _need(op: Op):
    """Qubits that must be local for ``op``, or None if it cannot be blocked."""
    k = op.kind
    if k == "mat":
        # 5-target matrices run faster as their own pass (in-block: 4.9 ms per
        # gate at 26 q vs 3.0 ms standalone; register pressure)
        if len(op.qubits) > MAX_BLOCK_TARGETS or len(op.qubits) == 0:
            return None
        return set(op.qubits)
    if k == "mcx":
        return set(op.qubits)
    if k == "swap":
        return set(op.qubits)
    if k == "diag":
        return set() if len(op.qubits) <= 8 else None
    if k in ("mcphase", "gphase"):
        return set()
    return None


PHASE_TOL = 1e-9
MAX_PHASE_DIAG_QUBITS = 4   # diag ops up to this size become phase terms
MAX_TERMS = 512             # terms per phase-sum record
USE_PHASE_SUM = True        # module switch (benchmark A/B)


def _phase_terms(op: Op):
    """[(qubit tuple, angle)] with op == prod exp(i angle) over terms whose qubits
    are all 1, or None if ``op`` is not a unit-modulus diagonal."""
    k = op.kind
    if k in ("mcphase", "gphase"):
        z = complex(op.data)
        if abs(abs(z) - 1) > PHASE_TOL:
            return None
        return [(tuple(op.qubits) if k == "mcphase" else (), float(np.angle(z)))]
    if k == "diag" and len(op.qubits) <= MAX_PHASE_DIAG_QUBITS:
        d = np.asarray(op.data, dtype=complex)
        if np.abs(np.abs(d) - 1).max() > PHASE_TOL:
            return None
        th = np.angle(d)
        m = len(op.qubits)
        # Moebius transform: th(x) = sum_{S subset of x} c_S
        c = th.copy()
        for b in range(m):
            bit = 1 << b
            for x in range(1 << m):
                if x & bit:
                    c[x] -= c[x ^ bit]
        out = []
        for S in range(1 << m):
            if abs(c[S]) > 1e-12:
                out.append((tuple(op.qubits[b] for b in range(m) if (S >> b) & 1), float(c[S])))
        return out
    return None


def _compile(ops: list[Op], local: list[int]):
    """Records (uint32, rows of BREC words) + matrix data for ``ops`` on ``local``.
    Runs of >= 2 unit-modulus diagonal ops become one phase-sum record."""
    pos = {q: i for i, q in enumerate(local)}
    rows: list[np.ndarray] = []
    data: list[np.ndarray] = []
    doff = 0

    def put(arr) -> int:
        nonlocal doff
        a = np.asarray(arr, dtype=np.complex128).ravel()
        data.append(a)
        o = doff
        doff += a.size
        return o

    def emit_phase(terms):
        merged: dict = {}
        for qs, th in terms:
            key = frozenset(qs)
            merged[key] = merged.get(key, 0.0) + th
        items = [(k, (t + np.pi) % (2 * np.pi) - np.pi) for k, t in merged.items()]
        items = [(k, t) for k, t in items if abs(t) > 1e-12]
        if not items:
            return
        for c0 in range(0, len(items), MAX_TERMS):
            chunk = items[c0:c0 + MAX_TERMS]
            T = len(chunk)
            ncont = (T + 7) // 8
            block = np.zeros((1 + ncont, BREC), dtype=np.uint32)
            block[0, 0] = 4
            block[0, 1] = T
            terms = block[1:].reshape(-1)
            for t, (qs, th) in enumerate(chunk):
                lm = nl = 0
                for q in qs:
                    if q in pos:
                        lm |= 1 << pos[q]
                    else:
                        nl |= 1 << q
                terms[4 * t] = lm
                terms[4 * t + 1] = nl & 0xFFFFFFFF
                terms[4 * t + 2] = nl >> 32
                terms[4 * t + 3] = np.float32(th).view(np.uint32)
            rows.extend(block)

    i = 0
    while i < len(ops):
        # a run of phase-like ops -> one phase-sum record
        j, terms = i, []
        while j < len(ops):
            pt = _phase_terms(ops[j])
            if pt is None:
                break
            terms.extend(pt)
            j += 1
        if USE_PHASE_SUM and j - i >= 2:
            emit_phase(terms)
            i = j
            continue
        op = ops[i]
        i += 1
        r = np.zeros(BREC, dtype=np.uint32)
        k = op.kind
        nl = 0
        lor = 0
        ins: list[int] = []
        if k in ("mat", "mcx", "swap"):
            for c in op.controls:
                if c in pos:
                    lor |= 1 << pos[c]
                    ins.append(pos[c])
                else:
                    nl |= 1 << c
            tpos = [pos[q] for q in op.qubits]
            ins.extend(tpos)
            if k == "mat":
                r[0] = 0
                r[1] = len(tpos)
                r[8:8 + len(tpos)] = tpos
                r[6] = put(op.data)
            else:
                r[0] = 3
                if k == "mcx":
                    o0, o1 = 0, 1 << tpos[0]
                else:
                    o0, o1 = 1 << tpos[0], 1 << tpos[1]
                r[7] = o0 | (o1 << 16)
        elif k == "mcphase":
            r[0] = 2
            for q in op.qubits:
                if q in pos:
                    lor |= 1 << pos[q]
                    ins.append(pos[q])
                else:
                    nl |= 1 << q
            r[6] = put([op.data])
        elif k in ("diag", "gphase"):
            r[0] = 1
            qs = op.qubits if k == "diag" else []
            r[1] = len(qs)
            r[8:8 + len(qs)] = [pos[q] if q in pos else (_NONLOCAL | q) for q in qs]
            r[6] = put(op.data if k == "diag" else [op.data])
        else:  # pragma: no cover - filtered by _need
            raise ValueError(k)
        ins.sort()
        r[2] = len(ins)
        r[16:16 + len(ins)] = ins
        r[3] = lor
        r[4] = nl & 0xFFFFFFFF
        r[5] = nl >> 32
        rows.append(r)
    recs = np.array(rows, dtype=np.uint32).reshape(-1, BREC)
    cdata = np.concatenate(data) if data else np.zeros(1, dtype=np.complex128)
    return recs, cdata


def _make_block(ops: list[Op], need: set, num_qubits: int, bits: int) -> Op:
    local = set(need)
    q = 0
    while len(local) < bits:  # fill with the lowest qubits (coalesced loads)
        local.add(q)
        q += 1
    local = sorted(local)
    recs, cdata = _compile(ops, local)
    touched = sorted({x for op in ops for x in op.all_qubits} | set(local))
    return Op("block", touched, {"local": local, "records": recs, "data": cdata,
                                 "ops": list(ops)}, name="block")


def block_ops(ops: list[Op], num_qubits: int, cfg: BlockConfig | None = None) -> list[Op]:
    cfg = cfg or BlockConfig()
    if not cfg.enable or num_qubits <= cfg.threshold:
        return ops
    bits = min(cfg.max_bits, MAX_BITS, num_qubits)
    out: list[Op] = []
    cur: list[Op] = []
    need: set = set()

    def close():
        nonlocal cur, need
        if len([o for o in cur if o.kind != "barrier"]) >= cfg.min_ops:
            out.append(_make_block([o for o in cur if o.kind != "barrier"], need,
                                   num_qubits, bits))
        else:
            out.extend(cur)
        cur, need = [], set()

    for op in ops:
        if op.kind == "barrier":
            if cur:
                cur.append(op)
            else:
                out.append(op)
            continue
        nd = _need(op)
        if nd is None:
            close()
            out.append(op)
            continue
        merged = need | nd
        if len(merged) > bits:
            close()
            merged = set(nd)
        cur.append(op)
        need = merged
    close()
    return out
