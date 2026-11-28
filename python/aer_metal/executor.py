"""Run lowered circuits on the GPU: shots, measurement, reset, saves, control flow.

Follows Aer's statevector State / Executor logic:
- if every measurement is at the end (only measures/barriers after the first
  measure) and there is no reset / control flow / classical store, the state is
  simulated once and the shots are *sampled* (Aer's measure-sampling
  optimisation);
- otherwise the deterministic prefix is simulated once and each shot continues
  from a GPU copy of it.
"""
from __future__ import annotations

import gc
import time
from collections import Counter, defaultdict

import numpy as np

from .batched import batchable, has_quantum_noise, run_batched
from .classical import ClassicalState
from .densitymatrix import MetalDensityMatrix
from .memory import gpu_states_that_fit, host_free_bytes, require_host, state_bytes
from .ops import UNITARY_KINDS, Op, apply_op
from .statevector import MetalStateVector

# "superop" ops only exist with the density matrix method, where they are deterministic
_DETERMINISTIC = UNITARY_KINDS | {"init", "stateprep", "barrier", "superop"}
_SAMPLING_BREAKERS = {"reset", "cf", "store", "init_comp", "break", "continue", "qerror",
                      "kraus"}
_TAIL_KINDS = {"measure", "roerror", "barrier"}  # ops a final sampling step can do
MAX_JOINT_MEASURE = 16   # diag kernel limit; larger measures are split
SAMPLE_PROBS_MAX = 20    # measured qubits <= this: sample from GPU probabilities
SV_DICT_THRESHOLD = 1e-6 # complex64 noise floor for *_dict outputs
SCAN_CHUNK = 1 << 24     # amplitudes per chunk when scanning large states on the host


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


# ---------------------------------------------------------------------------
# measurement primitives


def measure(sv: MetalStateVector, qubits, rng) -> list[int]:
    """Projective measurement of ``qubits``; returns one bit per qubit."""
    bits: list[int] = []
    for s in range(0, len(qubits), MAX_JOINT_MEASURE):
        grp = list(qubits[s:s + MAX_JOINT_MEASURE])
        p = np.maximum(sv.probabilities(grp), 0.0)
        tot = p.sum()
        out = int(rng.choice(len(p), p=p / tot))
        d = np.zeros(len(p), dtype=complex)
        d[out] = 1.0 / np.sqrt(p[out])
        sv.apply_diagonal(grp, d)
        bits.extend((out >> k) & 1 for k in range(len(grp)))
    return bits


def reset(sv: MetalStateVector, qubits, rng) -> None:
    bits = measure(sv, qubits, rng)
    for q, b in zip(qubits, bits):
        if b:
            sv.apply_mcx([], q)


# ---------------------------------------------------------------------------
# save_* instructions


def _density_matrix(psi: np.ndarray, n: int, qubits) -> np.ndarray:
    """Reduced density matrix of complex64 ``psi`` on ``qubits`` (complex128 result).
    Needs one complex64 transposed copy; the product is done in column chunks."""
    T = psi.reshape([2] * n)  # axis j <-> qubit n-1-j
    keep = [n - 1 - q for q in reversed(list(qubits))]  # big-endian over qubits
    others = [a for a in range(n) if a not in keep]
    T = np.ascontiguousarray(np.transpose(T, keep + others)).reshape(1 << len(keep), -1)
    rho = np.zeros((T.shape[0], T.shape[0]), dtype=np.complex128)
    step = max(1, SCAN_CHUNK // T.shape[0])
    for c in range(0, T.shape[1], step):
        blk = T[:, c:c + step].astype(np.complex128)
        rho += blk @ blk.conj().T
    return rho


def _nonzero_dict(v: np.ndarray) -> dict:
    out = {}
    for s in range(0, len(v), SCAN_CHUNK):
        blk = v[s:s + SCAN_CHUNK]
        for i in np.nonzero(np.abs(blk) > SV_DICT_THRESHOLD)[0]:
            out[hex(s + int(i))] = complex(blk[i])
    return out


def _save_value_dm(dm: MetalDensityMatrix, op: Op):
    """Aer density_matrix State::apply_save_*."""
    name, qs, params = op.name, op.qubits, op.data
    if name in ("save_probabilities", "save_probabilities_dict"):
        return dm.probabilities(qs)
    if name == "save_amplitudes_sq":
        d = dm.diagonal()
        return np.array([d[int(i)] for i in params], dtype=float)
    if name in ("save_expval", "save_expval_var"):
        mean = sq = 0.0
        for label, coeffs in params:
            c0, c1 = float(np.real(coeffs[0])), float(np.real(coeffs[1]))
            e = dm.expval_pauli_label(label, qs) if set(label) != {"I"} else dm.trace()
            mean += c0 * e
            sq += c1 * e
        return mean if name == "save_expval" else np.array([mean, sq - mean * mean])
    if name == "save_density_matrix":
        return dm.reduced_density_matrix(qs)
    raise ValueError(f"{name} is not supported by the density_matrix method")


def _save_value(sv: MetalStateVector, op: Op):
    if getattr(sv, "is_density_matrix", False):
        return _save_value_dm(sv, op)
    name, qs, params = op.name, op.qubits, op.data
    n = sv.num_qubits
    if name in ("save_statevector", "save_state"):
        # complex128 Statevector when it fits; otherwise a complex64 ndarray copy
        if state_bytes(n, 16) <= host_free_bytes():
            return np.asarray(sv.view(), dtype=np.complex128)
        require_host(state_bytes(n), f"{name} on {n} qubits",
                     "Use aer_metal.metal_state_array(qc) for a zero-copy final state.")
        return sv.to_numpy()
    if name == "save_statevector_dict":
        return _nonzero_dict(sv.view())
    if name in ("save_probabilities", "save_probabilities_dict"):
        return sv.probabilities(qs)
    if name in ("save_amplitudes", "save_amplitudes_sq"):
        v = sv.view()
        a = np.array([complex(v[int(i)]) for i in params], dtype=np.complex128)
        return a if name == "save_amplitudes" else np.abs(a) ** 2
    if name in ("save_expval", "save_expval_var"):
        mean = 0.0
        sq = 0.0
        for label, coeffs in params:
            c0, c1 = float(np.real(coeffs[0])), float(np.real(coeffs[1]))
            e = sv.expval_pauli_label(label, qs) if set(label) != {"I"} else sv.norm()
            mean += c0 * e
            sq += c1 * e
        if name == "save_expval":
            return mean
        return np.array([mean, sq - mean * mean])
    if name == "save_density_matrix":
        require_host(state_bytes(n), f"save_density_matrix on {n} qubits")
        return _density_matrix(sv.view(), n, qs)
    raise NotImplementedError(name)


def _wrap(name: str, value, num_qubits_saved: int):
    from qiskit.quantum_info import DensityMatrix, Statevector
    from qiskit.result import ProbDistribution

    if name in ("save_statevector", "save_state"):
        # too large for complex128: returned as a raw complex64 ndarray
        return Statevector(value) if value.dtype == np.complex128 else value
    if name == "save_probabilities_dict":
        return ProbDistribution({i: float(p) for i, p in enumerate(value) if p > 1e-12})
    if name == "save_density_matrix":
        return DensityMatrix(value)
    if name == "save_expval":
        return float(value)
    return value


class SaveStore:
    def __init__(self):
        self.entries: dict = {}

    def record(self, op: Op, value, memhex: str, weight: int = 1):
        label, subtype = op.clbits
        if label == "_method_":
            label = "statevector"
        e = self.entries.setdefault(label, {"op": op, "subtype": subtype, "single": None,
                                            "list": [], "sum": None, "count": 0,
                                            "c": defaultdict(lambda: {"single": None,
                                                                      "list": [], "sum": None,
                                                                      "count": 0})})
        slot = e["c"][memhex] if subtype.startswith("c_") else e
        base = subtype[2:] if subtype.startswith("c_") else subtype
        if base == "single":
            slot["single"] = value
        elif base == "list":
            slot["list"].extend([value] * weight)
        else:  # average / accum
            if isinstance(value, dict):
                acc = slot["sum"] or {}
                for k, v in value.items():
                    acc[k] = acc.get(k, 0) + weight * v
                slot["sum"] = acc
            else:
                wv = value * weight
                slot["sum"] = wv if slot["sum"] is None else slot["sum"] + wv
            slot["count"] += weight

    def results(self) -> dict:
        out = {}
        for label, e in self.entries.items():
            op, subtype = e["op"], e["subtype"]
            base = subtype[2:] if subtype.startswith("c_") else subtype

            def fin(slot):
                if base == "single":
                    return _wrap(op.name, slot["single"], len(op.qubits))
                if base == "list":
                    return [_wrap(op.name, v, len(op.qubits)) for v in slot["list"]]
                val = slot["sum"]
                if base == "average" and slot["count"]:
                    if isinstance(val, dict):
                        val = {k: v / slot["count"] for k, v in val.items()}
                    else:
                        val = val / slot["count"]
                return _wrap(op.name, val, len(op.qubits))

            if subtype.startswith("c_"):
                out[label] = {k: fin(s) for k, s in e["c"].items()}
            else:
                out[label] = fin(e)
        return out


# ---------------------------------------------------------------------------
# op interpreter with shot branching (after Aer's shot_branching.hpp): a
# Branch is one state + classical register shared by ``shots`` shots. A
# measurement splits a branch by a multinomial draw over the outcomes, so the
# number of GPU states is the number of distinct measurement histories, not
# the number of shots.


class TooManyBranches(Exception):
    pass


class Branch:
    __slots__ = ("sv", "cls", "shots", "brk", "cont")

    def __init__(self, sv, cls, shots):
        self.sv, self.cls, self.shots = sv, cls, shots
        self.brk = self.cont = False


def make_state(num_qubits: int, density: bool = False):
    return MetalDensityMatrix(num_qubits) if density else MetalStateVector(num_qubits)


class Env:
    def __init__(self, rng, saves: SaveStore, num_qubits: int, max_branches: int,
                 density: bool = False):
        self.rng, self.saves = rng, saves
        self.num_qubits, self.max_branches = num_qubits, max_branches
        self.density = density
        self.live = 0  # number of live Branch states

    def new_state(self, src: MetalStateVector) -> MetalStateVector:
        if self.live >= self.max_branches:
            raise TooManyBranches()
        sv = make_state(self.num_qubits, self.density)
        sv.copy_from(src)
        self.live += 1
        return sv


def _split_measure(b: Branch, qubits, clbits, env: Env, then_reset: bool) -> list[Branch]:
    """Measure ``qubits`` of branch b; returns the branches per outcome."""
    branches = [b]
    for s in range(0, len(qubits), MAX_JOINT_MEASURE):
        grp = list(qubits[s:s + MAX_JOINT_MEASURE])
        cgrp = list(clbits[s:s + MAX_JOINT_MEASURE]) if clbits else []
        nxt = []
        for br in branches:
            p = np.maximum(br.sv.probabilities(grp), 0.0)
            tot = p.sum()
            if br.shots == 1:
                outs = [(int(env.rng.choice(len(p), p=p / tot)), 1)]
            else:
                cnt = env.rng.multinomial(br.shots, p / tot)
                outs = [(int(o), int(cnt[o])) for o in np.nonzero(cnt)[0]]
            # copies for every outcome but the first, taken before projecting
            states = [br.sv] + [env.new_state(br.sv) for _ in outs[1:]]
            for (o, c), sv in zip(outs, states):
                d = np.zeros(len(p), dtype=complex)
                d[o] = 1.0 / np.sqrt(p[o])
                sv.apply_diagonal(grp, d)
                cls = br.cls if sv is br.sv else br.cls.copy()
                for k, q in enumerate(grp):
                    bit = (o >> k) & 1
                    if cgrp:
                        cls.bits[cgrp[k]] = bit
                    if then_reset and bit:
                        sv.apply_mcx([], q)
                nb = Branch(sv, cls, c)
                nxt.append(nb)
        branches = nxt
    return branches


def _split(b: Branch, groups, env: Env, copy_cls: bool = True) -> list[tuple]:
    """[(count, payload)] -> [(Branch, payload)]: the first group keeps b's state, the
    others get GPU copies (all taken before any group is applied)."""
    if len(groups) == 1:
        b.shots = groups[0][0]
        return [(b, groups[0][1])]
    out = [(Branch(b.sv, b.cls, groups[0][0]), groups[0][1])]
    for c, payload in groups[1:]:
        out.append((Branch(env.new_state(b.sv), b.cls.copy() if copy_cls else b.cls, c),
                    payload))
    return out


def _run_qerror(b: Branch, op: Op, env: Env) -> list[Branch]:
    """Runtime noise sampling (Aer Branch::apply_runtime_noise_sampling): each shot of
    the branch draws one term of the error; shots with the same term share a branch."""
    from .noise import remap

    groups = op.data.sample(env.rng, b.shots)
    out = []
    for nb, local_ops in _split(b, groups, env):
        if not local_ops:
            out.append(nb)
            continue
        out.extend(run_ops([nb], remap(local_ops, op.qubits), env))
    return out


def kraus_probabilities(sv: MetalStateVector, qubits, mats) -> np.ndarray:
    """p_j = ||K_j psi||^2 = Tr(K_j rho K_j^dag) from the reduced density matrix."""
    rho = sv.reduced_density_matrix(qubits)
    p = np.array([np.real(np.trace(K @ rho @ K.conj().T)) for K in mats])
    return np.maximum(p, 0.0)


def _run_kraus(b: Branch, op: Op, env: Env) -> list[Branch]:
    """Aer State::apply_kraus: pick K_j with probability ||K_j psi||^2, apply
    K_j / sqrt(p_j). For a branch, one multinomial over the shots."""
    mats = op.data
    p = kraus_probabilities(b.sv, op.qubits, mats)
    tot = p.sum()
    if b.shots == 1:
        j = int(env.rng.choice(len(p), p=p / tot))
        groups = [(1, j)]
    else:
        cnt = env.rng.multinomial(b.shots, p / tot)
        nz = sorted(np.nonzero(cnt)[0], key=lambda j: -cnt[j])
        groups = [(int(cnt[j]), int(j)) for j in nz]
    out = []
    for nb, j in _split(b, groups, env):
        nb.sv.apply_matrix(op.qubits, mats[j] / np.sqrt(p[j]))
        out.append(nb)
    return out


def _run_roerror(b: Branch, op: Op, env: Env) -> list[Branch]:
    """ClassicalRegister::apply_roerror: reported value ~ P[actual]."""
    cb = op.clbits
    actual = b.cls.read_reg(cb)
    row = np.asarray(op.data[actual], dtype=float)
    if b.shots == 1:
        groups = [(1, int(env.rng.choice(len(row), p=row / row.sum())))]
    else:
        cnt = env.rng.multinomial(b.shots, row / row.sum())
        nz = sorted(np.nonzero(cnt)[0], key=lambda j: (j != actual, -cnt[j]))
        groups = [(int(cnt[j]), int(j)) for j in nz]
    out = []
    for nb, v in _split(b, groups, env):
        nb.cls.write_reg(cb, v)
        out.append(nb)
    return out


def _run_stateprep(b: Branch, op: Op, env: Env) -> list[Branch]:
    p0 = float(b.sv.probabilities(op.qubits)[0])
    if abs(p0 - 1.0) < 1e-4:
        b.sv.initialize_component(op.qubits, op.data)
        return [b]
    return run_ops([b], op.clbits[0].ops, env)


def run_ops(branches: list[Branch], ops: list[Op], env: Env) -> list[Branch]:
    for op in ops:
        k = op.kind
        active = [b for b in branches if not (b.brk or b.cont)]
        if not active:
            break
        if k in UNITARY_KINDS or k in ("init", "barrier"):
            for b in active:
                apply_op(b.sv, op)
            continue
        if k == "init_comp":
            for b in active:
                b.sv.initialize_component(op.qubits, op.data)
            continue
        if k == "superop":
            for b in active:
                b.sv.apply_superop(op.qubits, op.data)
            continue
        if k == "reset" and env.density:  # the reset channel, no branching
            for b in active:
                b.sv.apply_reset(op.qubits)
            continue
        if k == "save":
            for b in active:
                env.saves.record(op, _save_value(b.sv, op), b.cls.memory_hex(), b.shots)
            continue
        if k == "store":
            for b in active:
                op.data(b.cls)
            continue
        if k == "break":
            for b in active:
                b.brk = True
            continue
        if k == "continue":
            for b in active:
                b.cont = True
            continue
        inactive = [b for b in branches if b.brk or b.cont]
        out: list[Branch] = []
        if k in ("measure", "reset"):
            for b in active:
                out.extend(_split_measure(b, op.qubits, op.clbits if k == "measure" else [],
                                          env, then_reset=(k == "reset")))
        elif k == "stateprep":
            for b in active:
                out.extend(_run_stateprep(b, op, env))
        elif k == "qerror":
            for b in active:
                out.extend(_run_qerror(b, op, env))
        elif k == "kraus":
            for b in active:
                out.extend(_run_kraus(b, op, env))
        elif k == "roerror":
            for b in active:
                out.extend(_run_roerror(b, op, env))
        elif k == "cf":
            out = _run_cf(active, op.data, env)
        else:
            raise ValueError(f"unknown op kind {k}")
        branches = out + inactive
    return branches


def _partition(branches, pred):
    yes, no = [], []
    for b in branches:
        (yes if pred(b) else no).append(b)
    return yes, no


def _run_loop(branches, bodies_iter, cond, env) -> list[Branch]:
    """Generic loop driver. ``bodies_iter`` yields the block per iteration."""
    done: list[Branch] = []
    active = branches
    for block in bodies_iter:
        if cond is not None:
            go, stop = _partition(active, lambda b: cond(b.cls))
            done.extend(stop)
            active = go
        if not active:
            break
        res = run_ops(active, block.ops, env)
        active = []
        for b in res:
            b.cont = False
            if b.brk:
                b.brk = False
                done.append(b)
            else:
                active.append(b)
    return done + active


def _forever(block):
    while True:
        yield block


def _run_cf(branches, cf: dict, env: Env) -> list[Branch]:
    t = cf["type"]
    if t == "if":
        yes, no = _partition(branches, lambda b: cf["cond"](b.cls))
        out = run_ops(yes, cf["true"].ops, env) if yes else []
        if no:
            out += run_ops(no, cf["false"].ops, env) if cf["false"] is not None else no
        return out
    if t == "while":
        return _run_loop(branches, _forever(cf["body"]), cf["cond"], env)
    if t == "for":
        return _run_loop(branches, iter(cf["bodies"]), None, env)
    if t == "switch":
        groups: dict = {}
        for b in branches:
            v = cf["target"](b.cls)
            chosen = None
            for ci, (values, blk) in enumerate(cf["cases"]):
                if any(val is cf["default"] or val == v for val in values):
                    chosen = ci
                    break
            groups.setdefault(chosen, []).append(b)
        out = []
        for ci, grp in groups.items():
            out += grp if ci is None else run_ops(grp, cf["cases"][ci][1].ops, env)
        return out
    if t == "box":
        return run_ops(branches, cf["body"].ops, env)
    raise ValueError(t)


# ---------------------------------------------------------------------------
# circuit execution


def _drop_initial_resets(ops: list[Op]) -> list[Op]:
    """Resets before any other op act on |0..0> and are no-ops (Aer does the same)."""
    out = []
    touched = set()
    for op in ops:
        if (op.kind == "reset" or (op.kind == "superop" and op.name == "reset")) \
                and not (set(op.qubits) & touched):
            continue
        if op.kind not in ("barrier", "save", "store"):
            touched.update(op.all_qubits)
        out.append(op)
    return out


def can_sample(ops: list[Op]) -> bool:
    seen_measure = False
    for op in ops:
        if op.kind in _SAMPLING_BREAKERS:
            return False
        if op.kind == "measure":
            seen_measure = True
        elif seen_measure and op.kind not in _TAIL_KINDS:
            return False
    return True


def split_tail(ops: list[Op]) -> tuple[list[Op], list[Op]]:
    """(body, tail): tail = the longest suffix of measures / readout errors /
    barriers that starts with a measure (sampled per branch, like Aer's
    shot_branching_sampling_enable)."""
    i = len(ops)
    while i > 0 and ops[i - 1].kind in _TAIL_KINDS:
        i -= 1
    while i < len(ops) and ops[i].kind != "measure":
        i += 1
    return ops[:i], ops[i:]


def _sample_tail(sv: MetalStateVector, tail: list[Op], shots: int, rng, num_clbits: int,
                 base_bits=None) -> np.ndarray:
    """Sample ``shots`` runs of the measure / roerror tail from one state.
    Returns a (shots, num_clbits) uint8 bit matrix (column c = clbit c)."""
    bits = np.zeros((shots, num_clbits), dtype=np.uint8)
    if base_bits is not None and num_clbits:
        bits[:] = np.asarray(base_bits, dtype=np.uint8)
    mq = sorted({q for op in tail if op.kind == "measure" for q in op.qubits})
    if mq:
        pos = {q: i for i, q in enumerate(mq)}
        if len(mq) <= SAMPLE_PROBS_MAX:
            p = np.maximum(sv.probabilities(mq), 0.0)
            outs = rng.choice(len(p), size=shots, p=p / p.sum()).astype(np.int64)

            def bit_of(q):
                return ((outs >> pos[q]) & 1).astype(np.uint8)
        else:
            full = sv.sample_indices(rng, shots)

            def bit_of(q):
                return ((full >> np.uint64(q)) & np.uint64(1)).astype(np.uint8)
    for op in tail:
        if op.kind == "measure":
            for q, c in zip(op.qubits, op.clbits):
                bits[:, c] = bit_of(q)
        elif op.kind == "roerror":
            cb = op.clbits
            val = np.zeros(shots, dtype=np.int64)
            for k, c in enumerate(cb):
                val |= bits[:, c].astype(np.int64) << k
            cum = np.cumsum(np.asarray(op.data, dtype=float), axis=1)
            cum /= cum[:, -1:]
            r = rng.random(shots)
            new = (r[:, None] >= cum[val]).sum(axis=1)
            new = np.minimum(new, cum.shape[1] - 1)
            for k, c in enumerate(cb):
                bits[:, c] = (new >> k) & 1
    return bits


def _bits_to_hex(bits: np.ndarray) -> list[str]:
    shots, nc = bits.shape
    if nc <= 62:
        w = (np.int64(1) << np.arange(nc, dtype=np.int64))
        mem = bits.astype(np.int64) @ w if nc else np.zeros(shots, dtype=np.int64)
        return [hex(int(m)) for m in mem]
    out = []
    for row in bits:
        m = 0
        for c in np.nonzero(row)[0]:
            m |= 1 << int(c)
        out.append(hex(m))
    return out


def _sample_measures(sv: MetalStateVector, ops: list[Op], shots: int, rng, num_clbits: int):
    memory = _bits_to_hex(_sample_tail(sv, ops, shots, rng, num_clbits))
    return dict(Counter(memory)), memory


def _branch_budget(num_qubits: int, cap: int) -> int:
    """``num_qubits``: of the GPU vector (2n for an n-qubit density matrix)."""
    from . import _core

    ws = _core.device_info()["recommended_max_working_set_size"]
    per = 8 << num_qubits
    # never more than what is actually free right now (the base copy is taken first)
    return max(1, min(cap, int(0.25 * ws) // per, gpu_states_that_fit(num_qubits)))


def run_circuit(ops: list[Op], num_qubits: int, num_clbits: int, shots: int, rng,
                memory: bool = False, shot_branching: bool = True,
                max_branches: int = 4096, batched: bool = True,
                batched_max_qubits: int = 16, max_batch: int | None = None,
                density: bool = False) -> dict:
    """Execute lowered ``ops``; returns dict(counts, memory, data, metadata).
    ``density``: run on a MetalDensityMatrix (ops lowered with density=True)."""
    t0 = time.perf_counter()
    ops = _drop_initial_resets(ops)
    has_measure = any(op.kind == "measure" for op in ops) or any(op.kind == "cf" for op in ops)
    sv = make_state(num_qubits, density)
    nvec = 2 * num_qubits if density else num_qubits  # qubits of the GPU vector
    meta = {"method": "density_matrix" if density else "statevector", "device": "GPU",
            "precision": "single"}
    counts = memory_list = None
    saves = SaveStore()
    if can_sample(ops):
        fm = next((i for i, op in enumerate(ops) if op.kind == "measure"), len(ops))
        env = Env(rng, saves, num_qubits, 1, density)
        run_ops([Branch(sv, ClassicalState(num_clbits), max(shots, 1))], ops[:fm], env)
        meta["measure_sampling"] = True
        if fm < len(ops) and shots > 0:
            counts, memory_list = _sample_measures(sv, ops[fm:], shots, rng, num_clbits)
        elif num_clbits > 0 and shots > 0:
            counts = {"0x0": shots}
            memory_list = ["0x0"] * shots
    else:
        meta["measure_sampling"] = False
        p = 0
        while p < len(ops) and ops[p].kind in _DETERMINISTIC:
            p += 1
        prefix, rest = ops[:p], ops[p:]
        rest, tail = split_tail(rest)
        meta["tail_sampling"] = bool(tail)

        def finish(b):  # memory strings of a finished branch
            if not tail:
                return [b.cls.memory_hex()] * b.shots
            return _bits_to_hex(_sample_tail(b.sv, tail, b.shots, rng, num_clbits,
                                             b.cls.bits))
        env0 = Env(rng, saves, num_qubits, 1, density)
        run_ops([Branch(sv, ClassicalState(num_clbits), shots)], prefix, env0)
        results = None  # the prefix holds no saves, so `saves` is still empty here
        # a second state (branch base / per-shot work copy) may not fit at 32-33 q:
        # then every shot re-simulates the prefix on the one state
        budget = _branch_budget(nvec, max_branches) if shots > 1 else 0
        use_batch = (not density and batched and shots > 1 and num_qubits <= batched_max_qubits
                     and has_quantum_noise(rest) and batchable(rest + tail))
        if use_batch:
            # noisy trajectories: B shots per GPU pass (Aer batched shots)
            bits, info = run_batched(sv, rest, tail, num_qubits, num_clbits, shots,
                                     int(rng.integers(0, 2**63)), max_batch)
            memory_list = _bits_to_hex(bits)
            meta["batched_shots"] = True
            meta.update(info)
        elif shot_branching and budget >= 2 and gpu_states_that_fit(nvec) >= 2:
            base = make_state(num_qubits, density)
            base.copy_from(sv)
            env = Env(rng, saves, num_qubits, budget, density)
            env.live = 1
            try:
                results = run_ops([Branch(base, ClassicalState(num_clbits), shots)], rest, env)
                meta["shot_branching"] = True
                meta["num_branches"] = len(results)
            except TooManyBranches:
                results = None
                del base  # free the branch states before the per-shot fallback
                gc.collect()
                saves = SaveStore()
                meta["shot_branching"] = "fallback"
        if use_batch:
            pass
        elif results is not None:
            memory_list = []
            for b in results:
                memory_list.extend(finish(b))
            perm = rng.permutation(len(memory_list))
            memory_list = [memory_list[i] for i in perm]
        else:
            spare = shots > 1 and gpu_states_that_fit(nvec) >= 1
            meta["prefix_copy"] = spare
            work = make_state(num_qubits, density) if spare else sv
            env = Env(rng, saves, num_qubits, 1, density)
            memory_list = []
            for k in range(shots):
                if work is not sv:
                    work.copy_from(sv)
                elif k > 0:  # no spare state: rebuild the prefix in place
                    sv.set_basis(0)
                    run_ops([Branch(sv, ClassicalState(num_clbits), 1)], prefix, env0)
                fin = run_ops([Branch(work, ClassicalState(num_clbits), 1)], rest, env)
                for b in fin:
                    memory_list.extend(finish(b))
        counts = dict(Counter(memory_list)) if num_clbits > 0 else None
    sv.synchronize()
    meta["time_taken"] = time.perf_counter() - t0
    out = {"data": saves.results(), "metadata": meta}
    if counts is not None and (has_measure or num_clbits > 0):
        out["counts"] = counts
        if memory:
            out["memory"] = memory_list
    return out

