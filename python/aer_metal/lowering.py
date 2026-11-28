"""Lower a Qiskit circuit (with measure/reset/save/control flow) to Op lists."""
from __future__ import annotations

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


class Lowerer:
    def __init__(self, num_qubits: int, fusion: FusionConfig | None = None,
                 blocking: BlockConfig | None = None):
        self.num_qubits = num_qubits
        self.fusion = fusion or FusionConfig(enable=False)
        self.blocking = blocking or BlockConfig(enable=False)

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
            if name in _IGNORE:
                if name == "barrier":
                    flush_rec()
                    ops.append(Op("barrier", qs))
                continue
            if name == "measure":
                flush_rec()
                ops.append(Op("measure", qs, clbits=cs))
            elif name == "reset":
                flush_rec()
                ops.append(Op("reset", qs))
            elif name in ("initialize", "state_preparation"):
                flush_rec()
                ops.extend(self._lower_init(op, qs))
            elif name in SAVE_NAMES:
                flush_rec()
                ops.append(Op("save", qs, data=list(op.params), name=name,
                              clbits=[getattr(op, "_label", name),
                                      str(getattr(op, "_subtype", "single"))]))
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
        flush_rec()
        ops = fuse_circuit(ops, self.num_qubits, self.fusion)
        return block_ops(ops, self.num_qubits, self.blocking)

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
