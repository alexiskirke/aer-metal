"""Batched noisy trajectories on one GPU buffer.

Port of Qiskit Aer's batched-shots execution (``src/simulators/batch_shots_executor.hpp``
and the batched kernels of ``statevector/chunk/thrust_kernels.hpp``, Apache-2.0,
(C) Copyright IBM 2018-2023; see NOTICE), modified for Metal:

- ``B = 2^b`` trajectories of an ``n``-qubit circuit are one ``(n + b)``-qubit statevector;
  trajectory ``s`` holds the amplitudes whose high ``b`` bits equal ``s``. Every unitary
  kernel applies a gate on qubits ``< n`` to all trajectories in one dispatch, unchanged.
- noise and measurements that differ per trajectory are passed as data: a sampled Pauli
  per trajectory (``batched_pauli``), a per-trajectory matrix index + scale into a small
  matrix table (unitary noise terms, Kraus operators), per-trajectory projections
  (measure / reset) and per-trajectory reduced density matrices (Kraus probabilities).
- each trajectory draws its random numbers from its own counter-based stream
  (splitmix64 of the seed, its shot index and a draw counter), so the results do not depend
  on the batch size: ``B = 1`` (one trajectory at a time) gives the same counts as any
  other ``B`` for the same seed.
"""
from __future__ import annotations

import numpy as np

from .ops import UNITARY_KINDS, Op, apply_op
from .statevector import MetalStateVector

# Data loading on the batch state: init_comp (initialize on a subset, after its reset) is
# linear and acts only on its own qubits, so one call initializes every trajectory; init
# (whole register) re-tiles the loaded vector; stateprep loads directly when every
# trajectory has its targets in |0..0>, else runs its definition on the batch.
BATCH_KINDS = UNITARY_KINDS | {"barrier", "qerror", "kraus", "roerror", "measure", "reset",
                               "init_comp", "init", "stateprep"}
_TERM_KINDS = (UNITARY_KINDS - {"block"}) | {"reset", "kraus"}
MAX_BATCH_LOG = 14       # at most 16384 trajectories per batch
BATCH_AMPS_LOG = 26      # batch state of at most 2^26 amplitudes (512 MiB)
MAX_ERROR_QUBITS = 4     # bmat kernels: 1..4 qubits
MAX_KRAUS_QUBITS = 3     # brdm kernels: 1..3 qubits
MEASURE_GROUP = 4        # measure / reset: qubits per bmat pass (bmat: 1..4 qubits)
GPU_RESET = True         # reset: draw the outcome on the GPU (False: host path, as measure)

_M64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _mix(z: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser on a uint64 array (wrapping arithmetic)."""
    z = z ^ (z >> np.uint64(30))
    z = z * np.uint64(0xBF58476D1CE4E5B9)
    z = z ^ (z >> np.uint64(27))
    z = z * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


class TrajectoryRNG:
    """One independent uniform stream per trajectory, addressed by shot index."""

    def __init__(self, seed: int, shot_index: np.ndarray):
        s = np.asarray(shot_index, dtype=np.uint64)
        seed_mix = _mix(np.array([seed & _M64], dtype=np.uint64))[0]
        self.key = _mix(_mix(s * np.uint64(_GOLDEN) + np.uint64(1)) ^ seed_mix)
        self.k = 0

    def next(self) -> np.ndarray:
        """One uniform in [0, 1) per trajectory."""
        self.k += 1
        z = _mix(self.key + np.uint64((self.k * _GOLDEN) & _M64))
        return (z >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))

    def next_n(self, g: int) -> np.ndarray:
        """(B, g) uniforms."""
        return np.stack([self.next() for _ in range(g)], axis=1) if g else \
            np.zeros((len(self.key), 0))


# ---------------------------------------------------------------------------
# what can be batched


def _term_matrix(ops: list[Op], k: int) -> np.ndarray:
    """Dense matrix (local qubit 0 = LSB) of a list of unitary ops on k local qubits."""
    D = 1 << k
    M = np.eye(D, dtype=complex)
    for op in ops:
        if op.kind == "gphase":
            M = op.data * M
            continue
        qs = op.all_qubits
        m = op.matrix()
        kk = len(qs)
        T = M.reshape([2] * k + [D])           # axis j <-> local qubit k-1-j
        axes = [k - 1 - q for q in reversed(qs)]
        T = np.moveaxis(T, axes, list(range(kk)))
        sh = T.shape
        T = (m @ T.reshape(1 << kk, -1)).reshape(sh)
        M = np.moveaxis(T, list(range(kk)), axes).reshape(D, D)
    return M


def _pauli_masks(ops: list[Op]):
    """(x, z, phase) if ``ops`` is a product of single-qubit Paulis, else None."""
    x = z = 0
    ny = 0
    for op in ops:
        if op.controls or len(op.qubits) != 1:
            return None
        b = 1 << op.qubits[0]
        if op.kind == "mcx":
            x ^= b
        elif op.kind == "mcphase" and abs(complex(op.data) + 1) < 1e-12:
            z ^= b
        elif op.kind == "mat" and np.allclose(op.data, [[0, -1j], [1j, 0]]):
            if (x | z) & b:
                return None  # keep it simple: one Pauli per qubit
            x ^= b
            z ^= b
            ny += 1
        else:
            return None
    return x, z, 1j ** ny  # Y = i X Z


class _ErrorPlan:
    """Per CompiledError: how a batch applies a sampled term."""

    def __init__(self, err):
        self.k = err.num_qubits
        self.generators = err.rates is not None
        self.pauli = None
        self.table = None
        self.nonunitary: list[int] = []
        if self.generators:
            return
        masks = [_pauli_masks(t) for t in err.terms]
        if all(m is not None for m in masks):
            self.pauli = masks
            return
        tab, pos = [], []
        for j, t in enumerate(err.terms):
            if not t:
                pos.append(-1)
            elif all(op.kind in UNITARY_KINDS for op in t):
                pos.append(len(tab))
                tab.append(_term_matrix(t, self.k))
            else:
                pos.append(-1)
                self.nonunitary.append(j)
        self.table = np.array(tab, dtype=complex) if tab else None
        self.pos = np.array(pos, dtype=np.int64)


def _err_ok(err) -> bool:
    if err.rates is not None:
        return True
    for t in err.terms:
        for op in t:
            if op.kind not in _TERM_KINDS:
                return False
            if op.kind == "kraus" and len(op.qubits) > MAX_KRAUS_QUBITS:
                return False
            if op.kind in UNITARY_KINDS and len(op.all_qubits) > MAX_ERROR_QUBITS:
                return False
    return err.num_qubits <= MAX_ERROR_QUBITS


def batchable(ops: list[Op]) -> bool:
    """True when every op can run on a batch (no control flow, saves, initialize...)."""
    for op in ops:
        if op.kind not in BATCH_KINDS:
            return False
        if op.kind == "qerror" and not _err_ok(op.data):
            return False
        if op.kind == "kraus" and len(op.qubits) > MAX_KRAUS_QUBITS:
            return False
        if op.kind == "stateprep" and not batchable(op.clbits[0].ops):
            return False
    return True


def has_quantum_noise(ops: list[Op]) -> bool:
    return any(op.kind in ("qerror", "kraus") for op in ops)


def batch_log(num_qubits: int, shots: int, max_batch: int | None = None) -> int:
    """log2 of the batch size: enough for the shots, within the memory budget."""
    b = max(0, int(np.ceil(np.log2(max(shots, 1)))))
    b = min(b, MAX_BATCH_LOG, max(0, BATCH_AMPS_LOG - num_qubits))
    if max_batch is not None:
        b = min(b, int(np.floor(np.log2(max(int(max_batch), 1)))))
    return b


# ---------------------------------------------------------------------------
# the batch


class Batch:
    def __init__(self, base: MetalStateVector, n: int, b: int, num_clbits: int,
                 rng: TrajectoryRNG, state: MetalStateVector | None = None):
        self.n, self.b, self.B = n, b, 1 << b
        self.sv = state if state is not None else MetalStateVector(n + b)
        self.sv.copy_tiled(base)
        self.cls = np.zeros((self.B, num_clbits), dtype=np.uint8)
        self.rng = rng
        self._plans: dict = {}
        self._high = list(range(n, n + b))  # trajectory-index qubits

    # -- primitives ---------------------------------------------------------
    def _scale_flip(self, x: np.ndarray, ph: np.ndarray) -> None:
        self.sv.apply_batched_pauli(self.n, x, np.zeros(self.B, dtype=np.uint64), ph)

    def measure(self, qubits, clbits, reset: bool, mask=None) -> None:
        """Projective measurement of ``qubits`` in every (masked) trajectory, in groups
        of up to 4 qubits (one uniform per group). Per group: the trajectories'
        marginal probabilities in one GPU pass, the outcome o_s by inverse CDF, then one
        ``bmat`` pass applying |o><o| / sqrt(p) (measure) or |0><o| / sqrt(p) (reset)."""
        qubits = [int(q) for q in qubits]
        for g in range(0, len(qubits), MEASURE_GROUP):
            grp = qubits[g:g + MEASURE_GROUP]
            cgrp = list(clbits[g:g + MEASURE_GROUP]) if clbits else []
            self._measure_group(grp, cgrp, reset, mask)

    def _measure_group(self, grp, cgrp, reset, mask) -> None:
        u = self.rng.next()
        if mask is not None and not mask.any():
            return
        if reset and GPU_RESET and hasattr(self.sv._sv, "apply_batched_reset"):
            # outcome drawn and applied on the GPU: no host round trip per reset
            self.sv.apply_batched_reset(grp, self.n, u if mask is None else np.where(mask, u, -1.0))
            return
        m, D = len(grp), 1 << len(grp)
        p = np.maximum(np.asarray(self.sv.probabilities(grp + self._high)), 0.0)
        p = p.reshape(self.B, D)                         # index = o + s * D
        cum = np.cumsum(p, axis=1)
        o = np.minimum((u[:, None] * cum[:, -1:] >= cum).sum(axis=1), D - 1)
        po = p[np.arange(self.B), o]
        scale = 1.0 / np.sqrt(np.maximum(po, 1e-300))
        tab = self._reset_tab(m) if reset else self._proj_tab(m)
        idx = o.astype(np.int32)
        if mask is not None:
            idx = np.where(mask, idx, -1).astype(np.int32)
        self.sv.apply_batched_mat(grp, self.n, tab, idx, scale)
        if cgrp:
            rows = slice(None) if mask is None else mask
            for k, c in enumerate(cgrp):
                self.cls[rows, c] = ((o >> k) & 1).astype(np.uint8)[rows]

    @staticmethod
    def _proj_tab(m):
        D = 1 << m
        t = np.zeros((D, D, D), dtype=complex)
        t[np.arange(D), np.arange(D), np.arange(D)] = 1.0   # |o><o|
        return t

    @staticmethod
    def _reset_tab(m):
        D = 1 << m
        t = np.zeros((D, D, D), dtype=complex)
        t[np.arange(D), 0, np.arange(D)] = 1.0              # |0><o|
        return t

    def kraus(self, qubits, mats, mask=None) -> None:
        """Aer State::apply_kraus per trajectory: p_j = ||K_j psi||^2 from the
        trajectory's reduced density matrix, K_j / sqrt(p_j) applied."""
        u = self.rng.next()
        if mask is not None and not mask.any():
            return
        K = np.asarray(mats, dtype=complex)
        rho = self.sv.batched_rdm(qubits, self.n)
        KdK = np.einsum("jab,jac->jbc", K.conj(), K)           # K_j^dag K_j
        p = np.maximum(np.real(np.einsum("jbc,scb->sj", KdK, rho)), 0.0)
        cum = np.cumsum(p, axis=1)
        tot = cum[:, -1:]
        j = (u[:, None] * tot >= cum).sum(axis=1)
        j = np.minimum(j, len(K) - 1)
        pj = p[np.arange(self.B), j]
        scale = 1.0 / np.sqrt(np.maximum(pj, 1e-300))
        idx = j.astype(np.int32)
        if mask is not None:
            idx = np.where(mask, idx, -1).astype(np.int32)
        self.sv.apply_batched_mat(qubits, self.n, K, idx, scale)

    def roerror(self, clbits, P) -> None:
        """ClassicalRegister::apply_roerror per trajectory."""
        u = self.rng.next()
        val = np.zeros(self.B, dtype=np.int64)
        for k, c in enumerate(clbits):
            val |= self.cls[:, c].astype(np.int64) << k
        cum = np.cumsum(np.asarray(P, dtype=float), axis=1)
        cum /= cum[:, -1:]
        new = np.minimum((u[:, None] >= cum[val]).sum(axis=1), cum.shape[1] - 1)
        for k, c in enumerate(clbits):
            self.cls[:, c] = (new >> k) & 1

    def unitary(self, op: Op, mask=None) -> None:
        if mask is None:
            apply_op(self.sv, op)
            return
        if not mask.any():
            return
        if op.kind == "gphase":
            ph = np.where(mask, complex(op.data), 1.0).astype(complex)
            self._scale_flip(np.zeros(self.B, dtype=np.uint64), ph)
            return
        idx = np.where(mask, 0, -1).astype(np.int32)
        self.sv.apply_batched_mat(op.all_qubits, self.n, op.matrix()[None], idx,
                                  np.ones(self.B))

    def qerror(self, op: Op, mask=None) -> None:
        """Runtime noise sampling: every trajectory draws one term of the error."""
        from .noise import remap

        err, qs = op.data, op.qubits
        plan = self._plans.get(id(err))
        if plan is None:
            plan = self._plans[id(err)] = (_ErrorPlan(err), err)
        plan = plan[0]
        if plan.generators:
            # Aer sample_noise_generators: generator g fires with 1 - (1 + e^{-2 r_g}) / 2
            p_fire = 1.0 - (0.5 + 0.5 * np.exp(-2.0 * err.rates))
            fired = self.rng.next_n(len(err.rates)) < p_fire
            if mask is not None:
                fired &= mask[:, None]
            x = np.zeros(self.B, dtype=np.int64)
            z = np.zeros(self.B, dtype=np.int64)
            for g, (gx, gz) in enumerate(err._gen_masks):
                x ^= np.where(fired[:, g], _glob(gx, qs), 0)
                z ^= np.where(fired[:, g], _glob(gz, qs), 0)
            if (x | z).any():
                ny = np.array([bin(int(v)).count("1") for v in (x & z)])
                self.sv.apply_batched_pauli(self.n, x.astype(np.uint64), z.astype(np.uint64),
                                            (1j ** ny).astype(complex))
            return
        u = self.rng.next()
        j = np.minimum(np.searchsorted(err.cum, u, side="right"), len(err.terms) - 1)
        if mask is not None:
            j = np.where(mask, j, -1)
        if plan.pauli is not None:
            xs = np.array([_glob(m[0], qs) for m in plan.pauli] + [0], dtype=np.uint64)
            zs = np.array([_glob(m[1], qs) for m in plan.pauli] + [0], dtype=np.uint64)
            ph = np.array([m[2] for m in plan.pauli] + [1.0], dtype=complex)
            if (xs[j] | zs[j]).any():
                self.sv.apply_batched_pauli(self.n, xs[j], zs[j], ph[j])
            return
        if plan.table is not None:
            idx = np.where(j >= 0, plan.pos[np.maximum(j, 0)], -1).astype(np.int32)
            if (idx >= 0).any():
                self.sv.apply_batched_mat(qs, self.n, plan.table, idx, np.ones(self.B))
        for t in plan.nonunitary:  # fixed order: the draw counter does not depend on B
            self.run(remap(err.terms[t], qs), mask=(j == t))

    def load(self, op: Op) -> None:
        if op.kind == "init_comp":
            self.sv.initialize_component(op.qubits, op.data)
        elif op.kind == "init":
            one = MetalStateVector(self.n)
            apply_op(one, op)
            self.sv.copy_tiled(one)
        else:  # stateprep: as executor._run_stateprep, for all trajectories at once
            p0 = float(self.sv.probabilities(op.qubits)[0])  # summed over trajectories
            if p0 >= self.B - 1e-4:
                self.sv.initialize_component(op.qubits, op.data)
            else:
                self.run(op.clbits[0].ops)

    # -- interpreter -------------------------------------------------------
    def run(self, ops: list[Op], mask=None) -> None:
        for op in ops:
            k = op.kind
            if k in UNITARY_KINDS:
                self.unitary(op, mask)
            elif k == "barrier":
                continue
            elif k == "measure":
                self.measure(op.qubits, op.clbits, False, mask)
            elif k == "reset":
                self.measure(op.qubits, [], True, mask)
            elif k == "qerror":
                self.qerror(op, mask)
            elif k == "kraus":
                self.kraus(op.qubits, op.data, mask)
            elif k in ("init_comp", "init", "stateprep"):
                if mask is not None:
                    raise ValueError("initialize inside a noise term")
                self.load(op)
            elif k == "roerror":
                if mask is not None:
                    raise ValueError("readout error inside a noise term")
                self.roerror(op.clbits, op.data)
            else:
                raise ValueError(f"op kind {k} cannot run batched")

    def sample_tail(self, tail: list[Op]) -> None:
        """Final measures / readout errors: one sampled basis index per trajectory."""
        if not any(op.kind == "measure" for op in tail):
            return
        idx = self.sv.sample_batched(self.n, self.rng.next())
        for op in tail:
            if op.kind == "measure":
                for q, c in zip(op.qubits, op.clbits):
                    self.cls[:, c] = ((idx >> np.uint64(q)) & np.uint64(1)).astype(np.uint8)
            elif op.kind == "roerror":
                self.roerror(op.clbits, op.data)


def _glob(local_mask: int, qubits) -> int:
    g = 0
    for b, q in enumerate(qubits):
        if (local_mask >> b) & 1:
            g |= 1 << int(q)
    return g


def run_batched(base: MetalStateVector, body: list[Op], tail: list[Op], num_qubits: int,
                num_clbits: int, shots: int, seed: int, max_batch: int | None = None):
    """Run ``shots`` trajectories of ``body`` + ``tail`` from the state ``base``.
    Returns (bits (shots, num_clbits) uint8, info dict)."""
    b = batch_log(num_qubits, shots, max_batch)
    B = 1 << b
    bits = np.zeros((shots, num_clbits), dtype=np.uint8)
    state = None
    rounds = 0
    for start in range(0, shots, B):
        cnt = min(B, shots - start)
        bb = min(b, max(0, int(np.ceil(np.log2(cnt)))))
        if state is None or state.num_qubits != num_qubits + bb:
            state = None
            state = MetalStateVector(num_qubits + bb)
        rng = TrajectoryRNG(seed, np.arange(start, start + (1 << bb)))
        batch = Batch(base, num_qubits, bb, num_clbits, rng, state)
        batch.run(body)
        batch.sample_tail(tail)
        bits[start:start + cnt] = batch.cls[:cnt]
        rounds += 1
    return bits, {"batch_size": B, "batch_rounds": rounds}
