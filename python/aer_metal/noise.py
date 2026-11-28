"""Reading ``qiskit_aer.noise.NoiseModel`` objects (port of Aer's NoiseModel tables).

Follows ``src/noise/noise_model.hpp``, ``quantum_error.hpp`` and ``readout_error.hpp``
of Qiskit Aer (Apache-2.0, (C) Copyright IBM 2018-2021); see NOTICE.

``compile_noise_model(nm)`` turns a NoiseModel into a ``NoiseTable``:

- ``quantum[label][qubits or None] -> CompiledError`` (``None`` = all-qubit error),
- ``readout[qubits or None] -> assignment matrix P[actual][reported]``.

Each ``QuantumError`` term is compiled once into aer-metal ``Op``s on the error's local
qubits 0..k-1 and remapped to the instruction's qubits at lowering time, like Aer's
``QuantumError::sample_noise_circuits``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .ops import Op, OpRecorder

_PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_NO_OP = {"id", "delay", "barrier", "i"}


def pauli_ops(label: str, qubits) -> list[Op]:
    """Ops for a Pauli label (Qiskit order: label[-1] acts on qubits[0]), no phase."""
    ops = []
    for k, ch in enumerate(reversed(label)):
        q = int(qubits[k])
        if ch == "X":
            ops.append(Op("mcx", [q], None, []))
        elif ch == "Z":
            ops.append(Op("mcphase", [q], -1.0 + 0j))
        elif ch == "Y":
            ops.append(Op("mat", [q], _PAULI_Y, []))
        elif ch != "I":
            raise ValueError(f"bad Pauli character {ch!r}")
    return ops


def remap(ops: list[Op], qubits) -> list[Op]:
    """Ops on error-local qubits 0..k-1 -> ops on ``qubits``."""
    out = []
    for op in ops:
        out.append(Op(op.kind, [int(qubits[q]) for q in op.qubits], op.data,
                      [int(qubits[c]) for c in op.controls], list(op.clbits), op.name))
    return out


@dataclass
class CompiledError:
    """One QuantumError / PauliError / PauliLindbladError, ready to sample."""

    num_qubits: int
    probs: np.ndarray                    # term probabilities (empty for generator errors)
    terms: list = field(default_factory=list)   # list[list[Op]] on local qubits
    has_kraus: bool = False              # some term holds a non-unitary kraus instruction
    has_reset: bool = False
    rates: np.ndarray | None = None      # PauliLindbladError: generator rates
    generators: list | None = None       # PauliLindbladError: generator labels
    source: object = None                # the qiskit_aer error object

    @cached_property
    def cum(self) -> np.ndarray:
        c = np.cumsum(self.probs)
        return c / c[-1]

    @cached_property
    def identity(self) -> np.ndarray:
        """Per term: True when the term does nothing (no ops)."""
        return np.array([len(t) == 0 for t in self.terms], dtype=bool)

    # -- channel representations (Aer: compute_superoperator / compute_kraus) ----
    @cached_property
    def superop(self) -> np.ndarray:
        from qiskit.quantum_info import SuperOp

        return np.asarray(SuperOp(self.source.to_quantumchannel()).data, dtype=complex)

    @cached_property
    def kraus(self) -> list[np.ndarray]:
        """Canonical Kraus set of the whole channel (Aer: Utils::superop2kraus)."""
        from qiskit.quantum_info import Kraus, SuperOp

        k = Kraus(SuperOp(self.superop))
        return [np.asarray(m, dtype=complex) for m in k.data]

    # -- sampling ---------------------------------------------------------
    def sample(self, rng, shots: int):
        """Sample ``shots`` terms. Returns a list of (count, local ops) with
        identity draws (if any) first."""
        if self.rates is not None:
            return self._sample_generators(rng, shots)
        if shots == 1:
            j = int(np.searchsorted(self.cum, rng.random(), side="right"))
            j = min(j, len(self.terms) - 1)
            return [(1, self.terms[j])]
        cnt = rng.multinomial(shots, self.probs / self.probs.sum())
        nz = np.nonzero(cnt)[0]
        ident = [j for j in nz if self.identity[j]]
        other = [j for j in nz if not self.identity[j]]
        return [(int(cnt[j]), self.terms[j]) for j in ident + other]

    def _sample_generators(self, rng, shots: int):
        # Aer sample_noise_generators: generator i fires with prob 1 - (0.5 + 0.5 e^{-2r})
        p_fire = 1.0 - (0.5 + 0.5 * np.exp(-2.0 * self.rates))
        fired = rng.random((shots, len(self.rates))) < p_fire  # (shots, G)
        x = np.zeros(shots, dtype=np.int64)
        z = np.zeros(shots, dtype=np.int64)
        for g, (gx, gz) in enumerate(self._gen_masks):
            x ^= np.where(fired[:, g], gx, 0)
            z ^= np.where(fired[:, g], gz, 0)
        key = (x << self.num_qubits) | z
        uniq, cnt = np.unique(key, return_counts=True)
        order = sorted(range(len(uniq)), key=lambda i: uniq[i] != 0)  # identity first
        out = []
        for i in order:
            u = int(uniq[i])
            xm, zm = u >> self.num_qubits, u & ((1 << self.num_qubits) - 1)
            out.append((int(cnt[i]), _xz_ops(xm, zm, self.num_qubits)))
        return out

    @cached_property
    def _gen_masks(self):
        out = []
        for lab in self.generators:
            xm = zm = 0
            for k, ch in enumerate(reversed(lab)):
                if ch in "XY":
                    xm |= 1 << k
                if ch in "ZY":
                    zm |= 1 << k
            out.append((xm, zm))
        return out


def _xz_ops(xm: int, zm: int, k: int) -> list[Op]:
    lab = "".join("Y" if (xm >> b) & 1 and (zm >> b) & 1 else "X" if (xm >> b) & 1
                  else "Z" if (zm >> b) & 1 else "I" for b in reversed(range(k)))
    return pauli_ops(lab, range(k))


def _compile_circuit(qc) -> tuple[list[Op], bool, bool]:
    """Ops (local qubits) of one error circuit; (ops, has_kraus, has_reset)."""
    from .circuit import apply_instruction

    rec = OpRecorder(qc.num_qubits)
    has_kraus = has_reset = False
    for inst in qc.data:
        op = inst.operation
        name = op.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if name in _NO_OP:
            continue
        if getattr(op, "condition", None):
            raise NotImplementedError("conditional instructions in noise circuits")
        if name == "measure":
            raise NotImplementedError("measure instructions in noise circuits")
        if name == "reset":
            rec.ops.append(Op("reset", qs))
            has_reset = True
        elif name == "kraus":
            mats = [np.asarray(m, dtype=complex) for m in op.params]
            if len(mats) == 1 and _is_unitary(mats[0]):
                rec.apply_matrix(qs, mats[0])
            else:
                rec.ops.append(Op("kraus", qs, mats))
                has_kraus = True
        elif name == "pauli":
            rec.ops.extend(pauli_ops(op.params[0], qs))
        elif name in ("initialize", "save_statevector") or inst.clbits:
            raise NotImplementedError(f"{name} instructions in noise circuits")
        else:
            apply_instruction(rec, op, qs)
    return rec.ops, has_kraus, has_reset


def _plabel(p) -> str:
    """Pauli label without phase."""
    lab = p if isinstance(p, str) else p.to_label()
    return lab.lstrip("-+i")


def _is_unitary(m: np.ndarray) -> bool:
    return m.shape[0] == m.shape[1] and np.allclose(m.conj().T @ m, np.eye(m.shape[0]),
                                                    atol=1e-10)


def compile_error(err) -> CompiledError:
    """QuantumError / PauliError / PauliLindbladError -> CompiledError."""
    cls = type(err).__name__
    k = int(err.num_qubits)
    if cls == "PauliLindbladError":
        return CompiledError(k, np.zeros(0), [], rates=np.asarray(err.rates, dtype=float),
                             generators=[_plabel(p) for p in err.generators],
                             source=err)
    if cls == "PauliError":
        probs = np.asarray(err.probabilities, dtype=float)
        if abs(probs.sum() - 1.0) > 1e-7 or (probs < 0).any():
            raise ValueError("PauliError: invalid probability vector (Aer requires a "
                             "CPTP Pauli channel)")
        terms = [pauli_ops(_plabel(p), range(k)) for p in err.paulis]
        return CompiledError(k, probs, terms, source=err)
    if cls != "QuantumError":
        raise NotImplementedError(f"noise error type {cls}")
    probs = np.asarray(err.probabilities, dtype=float)
    terms = []
    has_kraus = has_reset = False
    keep = []
    for p, circ in zip(probs, err.circuits):
        if p <= 1e-10:  # Aer QuantumError::set_circuits drops terms below threshold
            continue
        ops, hk, hr = _compile_circuit(circ)
        terms.append(ops)
        keep.append(p)
        has_kraus |= hk
        has_reset |= hr
    return CompiledError(k, np.asarray(keep), terms, has_kraus, has_reset, source=err)


@dataclass
class NoiseTable:
    quantum: dict = field(default_factory=dict)  # label -> {qubits|None: CompiledError}
    readout: dict = field(default_factory=dict)  # qubits|None -> P (2^k x 2^k)
    basis_gates: list = field(default_factory=list)
    model: object = None

    @property
    def has_quantum_errors(self) -> bool:
        return bool(self.quantum)

    @property
    def has_readout_errors(self) -> bool:
        return bool(self.readout)

    @property
    def is_ideal(self) -> bool:
        return not self.quantum and not self.readout

    @cached_property
    def has_kraus(self) -> bool:
        return any(e.has_kraus for tab in self.quantum.values() for e in tab.values())

    def has_label(self, label: str) -> bool:
        return label in self.quantum

    def quantum_errors(self, label: str, qubits, per_qubit: bool):
        """[(CompiledError, qubits)] for an instruction (Aer sample_local_quantum_noise).
        ``per_qubit``: measure / reset without a joint entry -> one lookup per qubit."""
        tab = self.quantum.get(label)
        if not tab:
            return []
        key = tuple(int(q) for q in qubits)
        if per_qubit and key not in tab:
            keys = [((q,), [q]) for q in key]
        else:
            keys = [(key, list(key))]
        out = []
        for kq, qs in keys:
            err = tab.get(kq, tab.get(None))
            if err is not None:
                if len(qs) < err.num_qubits:
                    raise ValueError(f"noise error on {err.num_qubits} qubits for "
                                     f"'{label}' on {len(qs)} qubits")
                out.append((err, qs[:err.num_qubits]))
        return out

    def readout_errors(self, qubits, clbits):
        """[(P, clbits)] for a measure (Aer sample_readout_noise)."""
        if not self.readout:
            return []
        key = tuple(int(q) for q in qubits)
        if key in self.readout:
            return [(self.readout[key], list(clbits))]
        out = []
        for q, c in zip(key, clbits):
            P = self.readout.get((q,), self.readout.get(None))
            if P is not None:
                out.append((P, [c]))
        return out


def compile_noise_model(nm) -> NoiseTable:
    """Read a ``qiskit_aer.noise.NoiseModel`` (its quantum and readout error tables)."""
    if nm is None:
        return NoiseTable()
    if getattr(nm, "_nonlocal_quantum_errors", None):
        raise NotImplementedError("non-local quantum errors are not supported")
    cache: dict = {}

    def comp(err):
        key = id(err)
        if key not in cache:
            cache[key] = (compile_error(err), err)  # keep err alive for the id
        return cache[key][0]

    t = NoiseTable(basis_gates=list(getattr(nm, "basis_gates", [])), model=nm)
    for label, err in nm._default_quantum_errors.items():
        t.quantum.setdefault(label, {})[None] = comp(err)
    for label, tab in nm._local_quantum_errors.items():
        for qubits, err in tab.items():
            t.quantum.setdefault(label, {})[tuple(int(q) for q in qubits)] = comp(err)
    if nm._default_readout_error is not None:
        t.readout[None] = np.asarray(nm._default_readout_error.probabilities, dtype=float)
    for qubits, ro in nm._local_readout_errors.items():
        t.readout[tuple(int(q) for q in qubits)] = np.asarray(ro.probabilities, dtype=float)
    return t
