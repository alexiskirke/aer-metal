"""Classical state of one shot and evaluation of control-flow conditions.

Conditions are compiled at lowering time into closures over *global* clbit
indices, so nested blocks (which reuse the outer circuit's Clbit objects but
renumber them) evaluate correctly.
"""
from __future__ import annotations

from qiskit.circuit import Clbit, ClassicalRegister
from qiskit.circuit.classical import expr, types


class ClassicalState:
    def __init__(self, num_clbits: int):
        self.bits = [0] * num_clbits
        self.vars: dict = {}

    def copy(self) -> "ClassicalState":
        c = ClassicalState(0)
        c.bits = list(self.bits)
        c.vars = dict(self.vars)
        return c

    def memory_int(self) -> int:
        v = 0
        for i, b in enumerate(self.bits):
            if b:
                v |= 1 << i
        return v

    def memory_hex(self) -> str:
        return hex(self.memory_int())

    def read_reg(self, idxs) -> int:
        v = 0
        for k, i in enumerate(idxs):
            if self.bits[i]:
                v |= 1 << k
        return v

    def write_reg(self, idxs, value: int) -> None:
        for k, i in enumerate(idxs):
            self.bits[i] = (value >> k) & 1


def _width(ty) -> int | None:
    return ty.width if isinstance(ty, types.Uint) else None


def compile_expr(e, bit_index):
    """Return f(ClassicalState) -> value. ``bit_index(Clbit) -> global index``."""
    if isinstance(e, expr.Value):
        v = e.value
        return lambda st: v
    if isinstance(e, expr.Var):
        var = e.var
        if isinstance(var, Clbit):
            i = bit_index(var)
            return lambda st: bool(st.bits[i])
        if isinstance(var, ClassicalRegister):
            idxs = [bit_index(b) for b in var]
            return lambda st: st.read_reg(idxs)
        key = e
        if isinstance(e.type, types.Bool):
            return lambda st: bool(st.vars.get(key, False))
        return lambda st: st.vars.get(key, 0)
    if isinstance(e, expr.Cast):
        f = compile_expr(e.operand, bit_index)
        if isinstance(e.type, types.Bool):
            return lambda st: bool(f(st))
        if isinstance(e.type, types.Uint):
            mask = (1 << e.type.width) - 1
            return lambda st: int(f(st)) & mask
        if isinstance(e.type, types.Float):
            return lambda st: float(f(st))
        raise NotImplementedError(f"cast to {e.type}")
    if isinstance(e, expr.Index):
        tgt = compile_expr(e.target, bit_index)
        idx = compile_expr(e.index, bit_index)
        return lambda st: bool((int(tgt(st)) >> int(idx(st))) & 1)
    if isinstance(e, expr.Unary):
        f = compile_expr(e.operand, bit_index)
        U = expr.Unary.Op
        if e.op == U.LOGIC_NOT:
            return lambda st: not f(st)
        if e.op == U.BIT_NOT:
            if isinstance(e.type, types.Bool):
                return lambda st: not f(st)
            mask = (1 << e.type.width) - 1
            return lambda st: (~int(f(st))) & mask
        if e.op == U.NEGATE:
            return lambda st: -f(st)
        raise NotImplementedError(f"unary {e.op}")
    if isinstance(e, expr.Binary):
        a = compile_expr(e.left, bit_index)
        b = compile_expr(e.right, bit_index)
        B = expr.Binary.Op
        w = _width(e.type)
        mask = (1 << w) - 1 if w else None

        def m(x):
            return int(x) & mask if mask is not None else x

        table = {
            B.BIT_AND: lambda st: m(a(st) & b(st)) if mask else bool(a(st) & b(st)),
            B.BIT_OR: lambda st: m(a(st) | b(st)) if mask else bool(a(st) | b(st)),
            B.BIT_XOR: lambda st: m(a(st) ^ b(st)) if mask else bool(a(st) ^ b(st)),
            B.LOGIC_AND: lambda st: bool(a(st)) and bool(b(st)),
            B.LOGIC_OR: lambda st: bool(a(st)) or bool(b(st)),
            B.EQUAL: lambda st: a(st) == b(st),
            B.NOT_EQUAL: lambda st: a(st) != b(st),
            B.LESS: lambda st: a(st) < b(st),
            B.LESS_EQUAL: lambda st: a(st) <= b(st),
            B.GREATER: lambda st: a(st) > b(st),
            B.GREATER_EQUAL: lambda st: a(st) >= b(st),
            B.SHIFT_LEFT: lambda st: m(int(a(st)) << int(b(st))),
            B.SHIFT_RIGHT: lambda st: m(int(a(st)) >> int(b(st))),
            B.ADD: lambda st: m(a(st) + b(st)),
            B.SUB: lambda st: m(a(st) - b(st)),
            B.MUL: lambda st: m(a(st) * b(st)),
            B.DIV: lambda st: (int(a(st)) // int(b(st))) if mask else a(st) / b(st),
        }
        if e.op not in table:
            raise NotImplementedError(f"binary {e.op}")
        return table[e.op]
    raise NotImplementedError(f"classical expression {type(e).__name__}")


def compile_condition(cond, bit_index):
    """Legacy (Clbit|ClassicalRegister, int) tuple or an Expr -> f(state) -> bool."""
    if isinstance(cond, tuple):
        target, val = cond
        if isinstance(target, Clbit):
            i = bit_index(target)
            return lambda st: st.bits[i] == int(val)
        idxs = [bit_index(b) for b in target]
        return lambda st: st.read_reg(idxs) == int(val)
    f = compile_expr(cond, bit_index)
    return lambda st: bool(f(st))


def compile_target(target, bit_index):
    """SwitchCase target (Clbit, ClassicalRegister or Expr) -> f(state) -> int."""
    if isinstance(target, Clbit):
        i = bit_index(target)
        return lambda st: st.bits[i]
    if isinstance(target, ClassicalRegister):
        idxs = [bit_index(b) for b in target]
        return lambda st: st.read_reg(idxs)
    f = compile_expr(target, bit_index)
    return lambda st: int(f(st))


def compile_store(lvalue, rvalue, bit_index):
    """Store instruction -> f(state) that performs the assignment."""
    rv = compile_expr(rvalue, bit_index)
    var = lvalue.var if isinstance(lvalue, expr.Var) else None
    if isinstance(var, Clbit):
        i = bit_index(var)

        def f(st):
            st.bits[i] = int(bool(rv(st)))
        return f
    if isinstance(var, ClassicalRegister):
        idxs = [bit_index(b) for b in var]

        def f(st):
            st.write_reg(idxs, int(rv(st)))
        return f
    if isinstance(lvalue, expr.Index):
        tgt = lvalue.target
        idx = compile_expr(lvalue.index, bit_index)
        if isinstance(tgt.var, ClassicalRegister):
            idxs = [bit_index(b) for b in tgt.var]

            def f(st):
                st.bits[idxs[int(idx(st))]] = int(bool(rv(st)))
            return f
        key = tgt

        def f(st):
            k = int(idx(st))
            v = int(st.vars.get(key, 0))
            v = (v | (1 << k)) if rv(st) else (v & ~(1 << k))
            st.vars[key] = v
        return f
    key = lvalue
    width = _width(lvalue.type)

    def f(st):
        v = rv(st)
        st.vars[key] = (int(v) & ((1 << width) - 1)) if width else v
    return f
