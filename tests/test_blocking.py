"""Threadgroup-memory blocking (blocking.py + block_apply kernel)."""
import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, quantum_volume
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector, random_unitary
from qiskit_aer import AerSimulator

from aer_metal import MetalSimulator
from aer_metal.blocking import BlockConfig, block_ops
from aer_metal.fusion import FusionConfig
from aer_metal.lowering import Lowerer
from aer_metal.ops import Op, apply_op
from aer_metal.statevector import MetalStateVector

BASIS = ["u", "cx", "cp", "ccx", "cswap", "rzz", "swap", "rz", "x", "h", "cz", "ry"]


def _run(ops, n):
    sv = MetalStateVector(n)
    for op in ops:
        apply_op(sv, op)
    return sv.to_numpy().astype(complex)


def _family(fam, n):
    if fam == "random":
        qc = random_circuit(n, 10, max_operands=4, seed=n)
    elif fam == "qft":
        qc = QuantumCircuit(n)
        qc.h(range(n))
        qc.append(QFTGate(n), range(n))
    else:
        qc = quantum_volume(n, n, seed=n)
    return transpile(qc, basis_gates=BASIS, optimization_level=0)


@pytest.mark.parametrize("n", [3, 8, 13, 16])
@pytest.mark.parametrize("fam", ["random", "qft", "qv"])
@pytest.mark.parametrize("fuse", [None, 2, 5])
@pytest.mark.parametrize("bits", [4, 12])
def test_blocked_matches_statevector(n, fam, fuse, bits):
    qc = _family(fam, n)
    fcfg = FusionConfig(enable=fuse is not None, threshold=0, max_qubit=fuse or 5)
    ops = Lowerer(n, fcfg).lower(qc)
    blocked = block_ops(ops, n, BlockConfig(max_bits=bits))
    assert n < 8 or any(o.kind == "block" for o in blocked)
    got = _run(blocked, n)
    ref = Statevector(qc).data
    assert np.abs(got - ref).max() < 1e-5


def test_nonlocal_controls_and_diagonal_bits():
    """Controls / diagonal bits outside the local set are read from the block index."""
    n, rng = 14, np.random.default_rng(3)
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    psi /= np.linalg.norm(psi)
    u2 = random_unitary(4, seed=1).data
    u1 = random_unitary(2, seed=2).data
    d3 = np.exp(1j * rng.uniform(0, 6, 8))
    ops = [
        Op("mat", [0, 1], u2, [13, 12]),        # non-local controls
        Op("mat", [2], u1, [3, 13]),            # mixed local / non-local controls
        Op("diag", [1, 13, 7], d3),             # diagonal with a non-local bit
        Op("mcphase", [0, 11, 13], 1j),         # phase with non-local bits
        Op("mcx", [4], None, [13, 0]),          # mcx, one non-local control
        Op("swap", [5, 6], None, [12]),         # controlled swap
        Op("gphase", [], np.exp(0.3j)),
        Op("mat", [3, 1, 0], random_unitary(8, seed=5).data, []),  # unsorted targets
    ]
    blocked = block_ops(ops, n, BlockConfig(max_bits=8))
    assert [o.kind for o in blocked] == ["block"]
    assert 13 not in blocked[0].data["local"] and 12 not in blocked[0].data["local"]

    def run(oplist):
        sv = MetalStateVector(n, psi)
        for op in oplist:
            apply_op(sv, op)
        return sv.to_numpy().astype(complex)

    assert np.abs(run(blocked) - run(ops)).max() < 1e-5


def test_block_splits_when_targets_exceed_local_bits():
    ops = [Op("mat", [q], np.eye(2), []) for q in range(10)]
    out = block_ops(ops, 10, BlockConfig(max_bits=4))
    assert [len(o.data["ops"]) for o in out] == [4, 4, 2]
    out = block_ops(ops[:9], 10, BlockConfig(max_bits=4))
    assert [o.kind for o in out] == ["block", "block", "mat"]  # a lone op stays plain


def test_unblockable_ops_close_the_block():
    perm = Op("perm", [0, 1], [(1, 2)])
    ops = [Op("mat", [0], np.eye(2), []), Op("mat", [1], np.eye(2), []), perm,
           Op("mat", [0], np.eye(2), []), Op("mat", [1], np.eye(2), [])]
    out = block_ops(ops, 6, BlockConfig(max_bits=4))
    assert [o.kind for o in out] == ["block", "perm", "block"]


def test_bad_records_rejected():
    sv = MetalStateVector(6)
    rec = np.zeros((1, 32), dtype=np.uint32)
    rec[0, 0] = 0
    rec[0, 1] = 1
    rec[0, 8] = 7  # target local bit 7 >= B = 4
    with pytest.raises(ValueError):
        sv.apply_block([0, 1, 2, 3], rec, np.eye(2, dtype=complex))
    rec[0, 8] = 0
    with pytest.raises(ValueError):  # matrix data too short
        sv.apply_block([0, 1, 2, 3], rec, np.ones(2, dtype=complex))
    with pytest.raises(ValueError):  # local qubits must ascend
        sv.apply_block([1, 0, 2, 3], rec, np.eye(2, dtype=complex))
    ps = np.zeros((2, 32), dtype=np.uint32)
    ps[0, 0], ps[0, 1] = 4, 1          # phase sum, one term
    ps[1, 1] = 1 << 2                  # non-local mask on qubit 2, which is local
    with pytest.raises(ValueError):
        sv.apply_block([0, 1, 2, 3], ps, np.ones(1, dtype=complex))
    ps[0, 1] = 9                       # 9 terms need 2 continuation records
    ps[1, 1] = 0
    with pytest.raises(ValueError):
        sv.apply_block([0, 1, 2, 3], ps, np.ones(1, dtype=complex))


@pytest.mark.parametrize("n", [14, 18])
def test_backend_blocking_vs_aer(n):
    qc = _family("qv", n)
    qc.save_statevector()
    m = MetalSimulator()
    on = m.run(qc, shots=1).result()
    off = m.run(qc, shots=1, blocking_enable=False).result()
    ref = AerSimulator(method="statevector").run(qc, shots=1).result().get_statevector().data
    for r in (on, off):
        v = r.get_statevector().data
        assert abs(np.vdot(v, ref)) ** 2 > 1 - 1e-5
    assert on.results[0].metadata["num_ops"] < off.results[0].metadata["num_ops"]


def test_backend_blocking_dynamic_circuit():
    """Blocks around mid-circuit measurement / reset / if_test."""
    n = 6
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure(2, 2)
    qc.reset(3)
    with qc.if_test((qc.clbits[2], 1)):
        qc.x(4)
        qc.h(5)
    qc.rz(0.3, 5)
    qc.h(5)
    qc.measure(range(n), range(n))
    a = MetalSimulator().run(qc, shots=4000, seed_simulator=1).result().get_counts()
    b = AerSimulator().run(qc, shots=4000, seed_simulator=1).result().get_counts()
    keys = set(a) | set(b)
    tvd = 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) / 4000 for k in keys)
    assert tvd < 0.05


@pytest.mark.parametrize("bits", [[0], [3, 1], [5, 13, 2], [0, 1, 2, 3], [6, 0, 13, 2, 9, 4],
                                  [1, 2, 3, 4, 5, 6, 7, 12]])
def test_block_diag_local_bit_counts(bits):
    """Unrolled (0-4 local bits) and generic (> 4) diagonal paths inside a block."""
    n, rng = 14, np.random.default_rng(len(bits))
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    psi /= np.linalg.norm(psi)
    d = np.exp(1j * rng.uniform(0, 6, 1 << len(bits)))
    ops = [Op("diag", bits, d), Op("mat", [0], random_unitary(2, seed=1).data, [])]
    blocked = block_ops(ops, n, BlockConfig(max_bits=10))
    assert [o.kind for o in blocked] == ["block"]

    def run(oplist):
        sv = MetalStateVector(n, psi)
        for op in oplist:
            apply_op(sv, op)
        return sv.to_numpy().astype(complex)

    assert np.abs(run(blocked) - run(ops)).max() < 1e-5


def test_phase_sum_record():
    """Runs of unit-modulus diagonals (cp, rz, s, t, global phase, small diag) become
    one phase-sum record; non-unit diagonals keep their own record."""
    import aer_metal.blocking as bl

    n, rng = 15, np.random.default_rng(7)
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    psi /= np.linalg.norm(psi)
    ops = [Op("mat", [0], random_unitary(2, seed=3).data, [])]
    for k in range(40):  # many terms, local and non-local masks -> > 8 terms (continuations)
        a, b = (3 * k) % n, (5 * k + 1) % n
        if a != b:
            ops.append(Op("mcphase", [a, b], np.exp(1j * 0.1 * (k + 1))))
    ops.append(Op("diag", [2], np.exp(1j * np.array([0.3, -1.2]))))          # rz-like
    ops.append(Op("diag", [1, 14, 4], np.exp(1j * rng.uniform(-3, 3, 8))))  # 3-bit diag
    ops.append(Op("gphase", [], np.exp(0.4j)))
    ops.append(Op("diag", [5], np.array([1.0, 0.5])))  # not unit modulus: own record
    ops.append(Op("mat", [1], random_unitary(2, seed=4).data, []))
    blocked = block_ops(ops, n, BlockConfig(max_bits=10))
    assert [o.kind for o in blocked] == ["block"]
    recs = blocked[0].data["records"]
    assert (recs[:, 0] == 4).sum() == 1 and recs[1, 1] > 8  # one phase sum, header at row 1

    def run(oplist):
        sv = MetalStateVector(n, psi)
        for op in oplist:
            apply_op(sv, op)
        return sv.to_numpy().astype(complex)

    want = run(ops)
    assert np.abs(run(blocked) - want).max() < 2e-6
    bl.USE_PHASE_SUM = False
    try:
        assert np.abs(run(block_ops(ops, n, BlockConfig(max_bits=10))) - want).max() < 2e-6
    finally:
        bl.USE_PHASE_SUM = True
