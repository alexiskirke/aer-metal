"""Lower a Qiskit circuit (with measure/reset/save/control flow) to Op lists."""
from __future__ import annotations

import numpy as np
from qiskit.circuit import (BoxOp, BreakLoopOp, ContinueLoopOp, ForLoopOp, IfElseOp,
                            QuantumCircuit, SwitchCaseOp, WhileLoopOp)
from qiskit.circuit.controlflow import CASE_DEFAULT

from . import classical
from .circuit import _vector_param, apply_instruction
from .blocking import BlockConfig, block_ops
from .fusion import FusionConfig, fuse_circuit
from .ops import Op, OpRecorder

SAVE_NAMES = {
    "save_statevector", "save_statevector_dict", "save_state", "save_probabilities",
    "save_probabilities_dict", "save_amplitudes", "save_amplitudes_sq", "save_expval",
    "save_expval_var", "save_density_matrix",
}
_IGNORE = {"barrier", "delay", "id"}
# save instructions the density matrix method cannot run (as in Aer)
DM_INVALID_SAVES = {"save_statevector", "save_statevector_dict", "save_amplitudes"}


class Block:
    """A control-flow body, lowered lazily (and cached) on first use."""

    def __init__(self, lowerer: "Lowerer", qc: QuantumCircuit, qmap, cmap):
        self.lowerer, self.qc, self.qmap, self.cmap = lowerer, qc, qmap, cmap
        self._ops = None

    @property
    def ops(self) -> list[Op]:
        if self._ops is None:
            self._ops = self.lowerer.lower(self.qc, self.qmap, self.cmap)
        return self._ops


def iter_operations(qc: QuantumCircuit):
    """Every operation of ``qc``, including those inside control-flow blocks."""
    for inst in qc.data:
        op = inst.operation
        yield op
        for blk in getattr(op, "blocks", ()) or ():
            yield from iter_operations(blk)


def circuit_channels(qc: QuantumCircuit) -> list:
    """QuantumError objects placed in ``qc`` as instructions (error.to_instruction())."""
    return [op._quantum_error for op in iter_operations(qc)
            if op.name == "quantum_channel" and hasattr(op, "_quantum_error")]


class Lowerer:
    """``noise``: a NoiseTable (noise.py) or None; ``noise_method``: how quantum errors
    are inserted -- "circuit" (sampled per shot at run time, Op "qerror"), "kraus"
    (canonical Kraus set of each error, Op "kraus") or "superop" (density matrix).
    ``density``: lower for the density matrix method (every error, kraus/superop
    instruction and reset becomes an Op "superop"; save_state saves the density
    matrix)."""

    def __init__(self, num_qubits: int, fusion: FusionConfig | None = None,
                 blocking: BlockConfig | None = None, noise=None,
                 noise_method: str = "circuit", density: bool = False):
        self.num_qubits = num_qubits
        self.fusion = fusion or FusionConfig(enable=False)
        self.blocking = blocking or BlockConfig(enable=False)
        self.noise = noise
        self.noise_method = "superop" if density and noise_method in ("kraus", "circuit") \
            else noise_method
        self.density = density
        self._compiled: dict = {}

    def _error_ops(self, err, qubits) -> list[Op]:
        if self.density or self.noise_method == "superop":
            return [Op("superop", list(qubits), err.superop)]
        if self.noise_method == "kraus":
            return [Op("kraus", list(qubits), err.kraus)]
        return [Op("qerror", list(qubits), err)]

    def _quantum_noise(self, label, qubits, per_qubit=False) -> list[Op]:
        if self.noise is None or not self.noise.quantum:
            return []
        out = []
        for err, qs in self.noise.quantum_errors(label, qubits, per_qubit):
            out.extend(self._error_ops(err, qs))
        return out

    def _channel_ops(self, op, qs) -> list[Op]:
        from .noise import compile_error

        err = op._quantum_error
        if id(err) not in self._compiled:
            self._compiled[id(err)] = (compile_error(err), err)
        return self._error_ops(self._compiled[id(err)][0], qs)

    def lower(self, qc: QuantumCircuit, qmap=None, cmap=None) -> list[Op]:
        if qmap is None:
            qmap = list(range(qc.num_qubits))
        if cmap is None:
            cmap = list(range(qc.num_clbits))

        def bit_index(clbit):
            return cmap[qc.find_bit(clbit).index]

        ops: list[Op] = []
        rec = OpRecorder(self.num_qubits)

        def flush_rec():
            if rec.ops:
                ops.extend(rec.ops)
                rec.ops = []

        gp = float(qc.global_phase) if not hasattr(qc.global_phase, "parameters") else None
        if gp is None:
            raise ValueError("circuit has unbound parameters in its global phase")
        if gp:
            import cmath
            ops.append(Op("gphase", [], cmath.exp(1j * gp)))

        for inst in qc.data:
            op = inst.operation
            name = op.name
            qs = [qmap[qc.find_bit(q).index] for q in inst.qubits]
            cs = [cmap[qc.find_bit(c).index] for c in inst.clbits]
            label = getattr(op, "label", None) or name
            if name in _IGNORE:
                if name == "barrier":
                    flush_rec()
                    ops.append(Op("barrier", qs))
                else:  # id / delay: no-ops, but they can carry noise
                    nz = self._quantum_noise(label, qs)
                    if nz:
                        flush_rec()
                        ops.extend(nz)
                continue
            if name == "measure":
                flush_rec()
                # Aer: errors on measure are applied before it, readout errors after
                ops.extend(self._quantum_noise(label, qs, per_qubit=True))
                ops.append(Op("measure", qs, clbits=cs))
                if self.noise is not None:
                    for P, cb in self.noise.readout_errors(qs, cs):
                        ops.append(Op("roerror", [], P, clbits=cb))
            elif name == "reset":
                flush_rec()
                if self.density:  # Aer DensityMatrix::apply_reset: the reset channel
                    from .densitymatrix import reset_superop

                    ops.extend(Op("superop", [q], reset_superop(1), name="reset") for q in qs)
                else:
                    ops.append(Op("reset", qs))
                ops.extend(self._quantum_noise(label, qs, per_qubit=True))
            elif name == "quantum_channel" and hasattr(op, "_quantum_error"):
                flush_rec()
                ops.extend(self._channel_ops(op, qs))
            elif name in ("kraus", "superop"):
                flush_rec()
                ops.append(self._kraus_instruction(op, qs))
            elif name in ("initialize", "state_preparation"):
                flush_rec()
                ops.extend(self._lower_init(op, qs))
            elif name in SAVE_NAMES:
                flush_rec()
                slabel = getattr(op, "_label", name)
                subtype = str(getattr(op, "_subtype", "single"))
                if self.density:
                    if name in DM_INVALID_SAVES:
                        raise ValueError(f"{name} is not supported by the density_matrix "
                                         "method (as in Qiskit Aer)")
                    if name == "save_state":
                        # Aer: the full density matrix; 'single' is remapped to 'average'
                        name = "save_density_matrix"
                        if slabel == "_method_":
                            slabel = "density_matrix"
                        subtype = {"single": "average", "c_single": "c_average"}.get(
                            subtype, subtype)
                ops.append(Op("save", qs, data=list(op.params), name=name,
                              clbits=[slabel, subtype]))
            elif isinstance(op, (IfElseOp, WhileLoopOp, ForLoopOp, SwitchCaseOp, BoxOp)):
                flush_rec()
                ops.append(self._lower_cf(op, qs, cs, bit_index))
            elif isinstance(op, BreakLoopOp):
                flush_rec()
                ops.append(Op("break"))
            elif isinstance(op, ContinueLoopOp):
                flush_rec()
                ops.append(Op("continue"))
            elif name == "store":
                flush_rec()
                ops.append(Op("store", data=classical.compile_store(op.lvalue, op.rvalue,
                                                                    bit_index)))
            elif getattr(op, "condition", None):
                raise NotImplementedError("legacy c_if conditions are not supported; "
                                          "use if_test")
            else:
                apply_instruction(rec, op, qs)
                nz = self._quantum_noise(label, qs)
                if nz:
                    flush_rec()
                    ops.extend(nz)
        flush_rec()
        ops = fuse_circuit(ops, self.num_qubits, self.fusion)
        return block_ops(ops, self.num_qubits, self.blocking)

    def _kraus_instruction(self, op, qs) -> Op:
        """A kraus / superop instruction placed in the circuit."""
        from qiskit.quantum_info import Kraus, SuperOp

        if self.density or self.noise_method == "superop":
            if op.name == "superop":
                return Op("superop", qs, np.asarray(op.params[0], dtype=complex))
            return Op("superop", qs, np.asarray(SuperOp(Kraus([np.asarray(m) for m in op.params])).data))
        if op.name == "superop":
            mats = Kraus(SuperOp(np.asarray(op.params[0], dtype=complex))).data
        else:
            mats = op.params
        return Op("kraus", qs, [np.asarray(m, dtype=complex) for m in mats])

    def _lower_init(self, op, qs):
        vec = _vector_param(op)
        if vec is None:  # label / integer forms: use the definition
            defn = op.definition
            return [o for o in self.lower(defn, qs, [])]
        if op.name == "initialize":
            if len(qs) == self.num_qubits:
                return [Op("init", qs, vec)]
            return [Op("reset", qs), Op("init_comp", qs, vec)]
        # state_preparation is a unitary that maps |0..0> to vec; load directly
        # when the targets are |0..0> at run time, else use its definition.
        return [Op("stateprep", qs, vec, name="state_preparation",
                   controls=[], clbits=[Block(self, op.definition, qs, [])])]

    def _lower_cf(self, op, qs, cs, bit_index):
        def block(body):
            return Block(self, body, qs, cs) if body is not None else None

        if isinstance(op, IfElseOp):
            cond = classical.compile_condition(op.condition, bit_index)
            tb, fb = op.params
            return Op("cf", qs, {"type": "if", "cond": cond, "true": block(tb),
                                 "false": block(fb)})
        if isinstance(op, WhileLoopOp):
            cond = classical.compile_condition(op.condition, bit_index)
            return Op("cf", qs, {"type": "while", "cond": cond, "body": block(op.params[0])})
        if isinstance(op, ForLoopOp):
            indexset, param, body = op.params
            blocks = []
            for v in indexset:
                b = body.assign_parameters({param: v}) if param is not None else body
                blocks.append(block(b))
            return Op("cf", qs, {"type": "for", "bodies": blocks})
        if isinstance(op, SwitchCaseOp):
            tgt = classical.compile_target(op.target, bit_index)
            cases = []
            for values, body in op.cases_specifier():
                cases.append((values, block(body)))
            return Op("cf", qs, {"type": "switch", "target": tgt, "cases": cases,
                                 "default": CASE_DEFAULT})
        if isinstance(op, BoxOp):
            return Op("cf", qs, {"type": "box", "body": block(op.params[0])})
        raise NotImplementedError(op.name)
