"""M2: MetalSimulator vs AerSimulator / exact references."""
import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import QFT, GroverOperator, QuantumVolume
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import SparsePauliOp, Statevector, random_statevector

import qiskit_aer  # noqa: F401  (adds save_* methods to QuantumCircuit)
from qiskit_aer import AerSimulator

from aer_metal import MetalSimulator

SHOTS = 20000


@pytest.fixture(scope="module")
def metal():
    return MetalSimulator()


@pytest.fixture(scope="module")
def aer():
    return AerSimulator(method="statevector")


def tvd(c1: dict, c2: dict) -> float:
    n1, n2 = sum(c1.values()), sum(c2.values())
    keys = set(c1) | set(c2)
    return 0.5 * sum(abs(c1.get(k, 0) / n1 - c2.get(k, 0) / n2) for k in keys)


def tvd_exact(counts: dict, probs: dict) -> float:
    n = sum(counts.values())
    keys = set(counts) | set(probs)
    return 0.5 * sum(abs(counts.get(k, 0) / n - probs.get(k, 0.0)) for k in keys)


def tvd_bound(num_outcomes: int, shots: int = SHOTS) -> float:
    # E[TVD] ~ 0.5 * sum sqrt(p(1-p)/N) <= 0.5 * sqrt(K/N); allow 3x margin.
    return 1.5 * np.sqrt(num_outcomes / shots) + 0.005


def exact_probs(qc: QuantumCircuit) -> dict:
    """Exact output distribution of a circuit whose measures are all at the end."""
    body = qc.remove_final_measurements(inplace=False)
    meas = [(qc.find_bit(i.qubits[0]).index, qc.find_bit(i.clbits[0]).index)
            for i in qc.data if i.operation.name == "measure"]
    p = Statevector(body).probabilities_dict()
    out: dict = {}
    width = qc.num_clbits
    for key, v in p.items():
        bits = key[::-1]
        val = 0
        for q, c in meas:
            if bits[q] == "1":
                val |= 1 << c
        k = format(val, f"0{width}b")
        out[k] = out.get(k, 0.0) + v
    return out


def ghz(n):
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure(range(n), range(n))
    return qc


def grover(n, marked):
    oracle = QuantumCircuit(n)
    oracle.x([i for i in range(n) if not (marked >> i) & 1])
    oracle.h(n - 1)
    oracle.mcx(list(range(n - 1)), n - 1)
    oracle.h(n - 1)
    oracle.x([i for i in range(n) if not (marked >> i) & 1])
    g = GroverOperator(oracle)
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for _ in range(int(np.pi / 4 * np.sqrt(2**n))):
        qc.compose(g, inplace=True)
    qc.measure(range(n), range(n))
    return qc


# ---------------------------------------------------------------------------
# counts on standard circuits


@pytest.mark.parametrize("name,qc", [
    ("ghz5", ghz(5)),
    ("ghz12", ghz(12)),
    ("qft6", (lambda: (lambda q: (q.h(range(6)), q.compose(QFT(6), inplace=True),
                                  q.measure_all(), q)[-1])(QuantumCircuit(6)))()),
    ("qv5", (lambda: (lambda q: (q.measure_all(), q)[-1])(QuantumVolume(5, seed=3).decompose()))()),
    ("grover4", grover(4, 0b1011)),
])
def test_counts_vs_exact_and_aer(metal, aer, name, qc):
    t = transpile(qc, metal)
    mc = metal.run(t, shots=SHOTS, seed_simulator=7).result().get_counts()
    ac = aer.run(transpile(qc, aer), shots=SHOTS, seed_simulator=7).result().get_counts()
    probs = exact_probs(qc)
    k = sum(1 for v in probs.values() if v > 1e-9)
    assert tvd_exact(mc, probs) < tvd_bound(k), name
    assert tvd(mc, ac) < 2 * tvd_bound(k), name


@pytest.mark.parametrize("seed", range(6))
def test_random_circuits_counts(metal, seed):
    qc = random_circuit(7, 10, max_operands=3, measure=True, seed=seed)
    mc = metal.run(qc, shots=SHOTS, seed_simulator=seed).result().get_counts()
    probs = exact_probs(qc)
    k = sum(1 for v in probs.values() if v > 1e-9)
    assert tvd_exact(mc, probs) < tvd_bound(k)


def test_untranspiled_qft_gate(metal):
    qc = QuantumCircuit(5)
    qc.x(1)
    qc.append(QFT(5), range(5))
    qc.save_statevector()
    sv = metal.run(qc, shots=1).result().get_statevector()
    ref = Statevector(qc.remove_final_measurements(inplace=False).decompose(reps=3)
                      if False else _strip_saves(qc))
    assert abs(np.vdot(ref.data, sv.data)) ** 2 > 1 - 1e-5


def _strip_saves(qc):
    out = qc.copy_empty_like()
    for inst in qc.data:
        if not inst.operation.name.startswith("save_"):
            out.append(inst)
    return out


# ---------------------------------------------------------------------------
# memory / registers / result format


def test_memory_and_registers(metal, aer):
    qr = QuantumRegister(3)
    a, b = ClassicalRegister(2, "a"), ClassicalRegister(1, "b")
    qc = QuantumCircuit(qr, a, b)
    qc.x(0)
    qc.h(2)
    qc.measure(0, a[1])
    qc.measure(2, b[0])
    r = metal.run(qc, shots=1000, memory=True, seed_simulator=3).result()
    mem = r.get_memory()
    assert len(mem) == 1000
    assert set(r.get_counts()) <= {"0 10", "1 10"}
    ra = aer.run(qc, shots=1000, memory=True, seed_simulator=3).result()
    assert set(r.get_counts()) == set(ra.get_counts())
    assert sum(r.get_counts().values()) == 1000


def test_counts_multiple_circuits(metal):
    r = metal.run([ghz(3), ghz(4)], shots=500, seed_simulator=1).result()
    assert set(r.get_counts(0)) == {"000", "111"}
    assert set(r.get_counts(1)) == {"0000", "1111"}


def test_seed_reproducible(metal):
    qc = QuantumVolume(4, seed=1).decompose()
    qc.measure_all()
    r1 = metal.run(qc, shots=300, seed_simulator=11, memory=True).result().get_memory()
    r2 = metal.run(qc, shots=300, seed_simulator=11, memory=True).result().get_memory()
    assert r1 == r2


# ---------------------------------------------------------------------------
# save_* instructions vs Aer


def _saves_circuit():
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.7, 2)
    qc.cry(0.4, 2, 3)
    qc.rz(0.3, 1)
    qc.save_statevector()
    qc.save_statevector_dict(label="svd")
    qc.save_probabilities([0, 2], label="p")
    qc.save_probabilities_dict([3, 1], label="pd")
    qc.save_amplitudes([0, 3, 5, 12], label="amp")
    qc.save_amplitudes_squared([0, 3, 5, 12], label="amp2")
    op = SparsePauliOp(["ZZII", "IXYZ", "XIIX"], [1.0, -0.5, 0.25])
    qc.save_expectation_value(op, [0, 1, 2, 3], label="e")
    qc.save_expectation_value_variance(op, [0, 1, 2, 3], label="ev")
    qc.save_expectation_value(SparsePauliOp(["XY"]), [3, 0], label="e2")
    qc.save_density_matrix([1, 2], label="rho")
    return qc


def test_saves_match_aer(metal, aer):
    qc = _saves_circuit()
    dm = metal.run(qc, shots=1).result().data(0)
    da = aer.run(qc, shots=1).result().data(0)
    np.testing.assert_allclose(dm["statevector"].data, da["statevector"].data, atol=2e-6)
    assert set(dm["svd"]) == set(da["svd"])
    for k in da["svd"]:
        assert abs(dm["svd"][k] - da["svd"][k]) < 2e-6
    np.testing.assert_allclose(dm["p"], da["p"], atol=2e-6)
    assert set(dm["pd"]) == set(da["pd"])
    for k in da["pd"]:
        assert abs(dm["pd"][k] - da["pd"][k]) < 2e-6
    np.testing.assert_allclose(dm["amp"], da["amp"], atol=2e-6)
    np.testing.assert_allclose(dm["amp2"], da["amp2"], atol=2e-6)
    assert abs(dm["e"] - da["e"]) < 2e-6
    np.testing.assert_allclose(dm["ev"], da["ev"], atol=2e-6)
    assert abs(dm["e2"] - da["e2"]) < 2e-6
    np.testing.assert_allclose(np.asarray(dm["rho"]), np.asarray(da["rho"]), atol=2e-6)


def test_save_pershot_and_conditional(metal, aer):
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.save_probabilities([0], label="avg")
    qc.save_probabilities([0], label="cond", conditional=True)
    qc.save_expectation_value(SparsePauliOp("Z"), [0], label="list", pershot=True)
    rm = metal.run(qc, shots=400, seed_simulator=5).result().data(0)
    ra = aer.run(qc, shots=400, seed_simulator=5).result().data(0)
    assert len(rm["list"]) == 400
    assert set(np.round(rm["list"], 5)) <= {1.0, -1.0}
    assert abs(rm["avg"][0] - 0.5) < 0.1
    assert set(rm["cond"]) == set(ra["cond"]) == {"0x0", "0x1"}
    np.testing.assert_allclose(rm["cond"]["0x0"], [1, 0], atol=1e-6)
    np.testing.assert_allclose(rm["cond"]["0x1"], [0, 1], atol=1e-6)


# ---------------------------------------------------------------------------
# mid-circuit measurement, reset, control flow


def test_reset_mid_circuit(metal, aer):
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.reset(0)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    mc = metal.run(qc, shots=SHOTS, seed_simulator=1).result().get_counts()
    ac = aer.run(qc, shots=SHOTS, seed_simulator=1).result().get_counts()
    assert set(mc) == {"00", "01", "10", "11"}
    assert tvd(mc, ac) < 2 * tvd_bound(4)


def test_teleportation_if_test(metal):
    theta = 1.1
    qc = QuantumCircuit(3, 3)
    qc.ry(theta, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    with qc.if_test((qc.clbits[1], 1)):
        qc.x(2)
    with qc.if_test((qc.clbits[0], 1)):
        qc.z(2)
    qc.measure(2, 2)
    c = metal.run(qc, shots=SHOTS, seed_simulator=2).result().get_counts()
    p1 = sum(v for k, v in c.items() if k[0] == "1") / SHOTS
    assert abs(p1 - np.sin(theta / 2) ** 2) < 0.02


def test_if_else_register_and_expr(metal, aer):
    qc = QuantumCircuit(3, 3)
    qc.h([0, 1])
    qc.measure([0, 1], [0, 1])
    creg = qc.cregs[0]
    with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])) as else_:
        qc.x(2)
    with else_:
        qc.h(2)
    qc.measure(2, 2)
    mc = metal.run(qc, shots=SHOTS, seed_simulator=4).result().get_counts()
    ac = aer.run(qc, shots=SHOTS, seed_simulator=4).result().get_counts()
    assert set(mc) == set(ac)
    assert tvd(mc, ac) < 2 * tvd_bound(7)
    assert mc.get("111", 0) / SHOTS == pytest.approx(0.25, abs=0.02)


def test_while_loop_repeat_until_success(metal):
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.reset(0)
        qc.h(0)
        qc.measure(0, 0)
    c = metal.run(qc, shots=500, seed_simulator=3).result().get_counts()
    assert c == {"1": 500}


def test_for_loop_and_switch(metal, aer):
    qc = QuantumCircuit(3, 2)
    th = Parameter("t")
    with qc.for_loop(range(3), th):
        qc.rx(th * 0.3, 0)
    qc.h(1)
    qc.measure([0, 1], [0, 1])
    with qc.switch(qc.cregs[0]) as case:
        with case(0):
            qc.x(2)
        with case(1, 2):
            qc.h(2)
        with case(case.DEFAULT):
            pass
    qc.save_probabilities([2], label="p2", conditional=True)
    rm = metal.run(qc, shots=SHOTS, seed_simulator=6).result()
    ra = aer.run(qc, shots=SHOTS, seed_simulator=6).result()
    assert tvd(rm.get_counts(), ra.get_counts()) < 2 * tvd_bound(4)
    dm, da = rm.data(0)["p2"], ra.data(0)["p2"]
    for k in da:
        np.testing.assert_allclose(dm[k], da[k], atol=1e-5)


def test_store_and_vars(metal):
    qc = QuantumCircuit(2, 2)
    flag = qc.add_var("flag", expr.lift(False))
    qc.x(0)
    qc.measure(0, 0)
    qc.store(flag, qc.clbits[0])
    with qc.if_test(flag):
        qc.x(1)
    qc.measure(1, 1)
    c = metal.run(qc, shots=100).result().get_counts()
    assert c == {"11": 100}


def test_break_continue(metal):
    qc = QuantumCircuit(1, 1)
    with qc.for_loop(range(5)):
        qc.x(0)
        qc.measure(0, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.break_loop()
    qc.measure(0, 0)
    assert metal.run(qc, shots=50).result().get_counts() == {"1": 50}


# ---------------------------------------------------------------------------
# initialize / state_preparation / parameters


def test_initialize_subset_mid_circuit(metal, aer):
    psi = random_statevector(4, seed=9)
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 2)
    qc.initialize(psi, [2, 1])
    qc.measure(range(3), range(3))
    mc = metal.run(qc, shots=SHOTS, seed_simulator=2).result().get_counts()
    ac = aer.run(qc, shots=SHOTS, seed_simulator=2).result().get_counts()
    assert tvd(mc, ac) < 2 * tvd_bound(8)


def test_state_preparation_direct_and_fallback(metal):
    psi = random_statevector(8, seed=4)
    qc = QuantumCircuit(4)
    qc.prepare_state(psi, [0, 2, 3])
    qc.save_statevector()
    sv = metal.run(qc, shots=1).result().get_statevector()
    ref = Statevector(_strip_saves(qc))
    assert abs(np.vdot(ref.data, sv.data)) ** 2 > 1 - 1e-5
    # non-|0> input: must use the unitary definition
    qc2 = QuantumCircuit(3)
    qc2.h(0)
    qc2.prepare_state(random_statevector(4, seed=1), [0, 1])
    qc2.save_statevector()
    sv2 = metal.run(qc2, shots=1).result().get_statevector()
    ref2 = Statevector(_strip_saves(qc2))
    assert abs(np.vdot(ref2.data, sv2.data)) ** 2 > 1 - 1e-5


def test_parameter_binds(metal):
    th = Parameter("th")
    qc = QuantumCircuit(1, 1)
    qc.ry(th, 0)
    qc.measure(0, 0)
    r = metal.run([qc], shots=4000, seed_simulator=1,
                  parameter_binds=[{th: [0.0, np.pi]}]).result()
    assert r.get_counts(0) == {"0": 4000}
    assert r.get_counts(1) == {"1": 4000}


def test_unbound_parameters_error(metal):
    qc = QuantumCircuit(1)
    qc.ry(Parameter("x"), 0)
    with pytest.raises(ValueError):
        metal.run(qc).result()


def test_noise_model_rejected(metal):
    with pytest.raises(NotImplementedError):
        metal.run(ghz(2), noise_model=object())


# ---------------------------------------------------------------------------
# primitives


def test_backend_sampler_v2(metal):
    from qiskit.primitives import BackendSamplerV2

    sampler = BackendSamplerV2(backend=metal)
    res = sampler.run([ghz(3)], shots=1000).result()
    counts = res[0].data.c.get_counts() if hasattr(res[0].data, "c") else \
        list(res[0].data.values())[0].get_counts()
    assert set(counts) == {"000", "111"}


def test_backend_estimator_v2(metal):
    from qiskit.primitives import BackendEstimatorV2

    qc = QuantumCircuit(3)
    qc.ry(0.7, 0)
    qc.cx(0, 1)
    qc.rx(0.4, 2)
    obs = SparsePauliOp(["ZZI", "IIZ", "XII"], coeffs=[1.0, 0.5, 0.25])
    exact = Statevector(qc).expectation_value(obs).real
    est = BackendEstimatorV2(backend=metal, options={"default_precision": 0.005})
    isa = transpile(qc, metal)
    ev = float(est.run([(isa, obs.apply_layout(isa.layout))]).result()[0].data.evs)
    assert abs(ev - exact) < 0.03


# ---------------------------------------------------------------------------
# shot branching vs per-shot execution (and the fallback when branches overflow)


def _dynamic_circuit():
    qc = QuantumCircuit(4, 4)
    qc.h(range(3))
    qc.cx(0, 3)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.ry(0.8, 1)
    qc.measure(1, 1)
    qc.reset(0)
    qc.cry(1.2, 2, 0)
    qc.measure([0, 2, 3], [0, 2, 3])
    qc.save_probabilities([1, 3], label="p")
    return qc


@pytest.mark.parametrize("opts", [
    {"shot_branching_enable": False},
    {"shot_branching_max_branches": 2},  # forces the per-shot fallback
    {},
])
def test_branching_modes_agree_with_aer(metal, aer, opts):
    qc = _dynamic_circuit()
    rm = metal.run(qc, shots=4000, seed_simulator=8, **opts).result()
    ra = aer.run(qc, shots=4000, seed_simulator=8).result()
    assert sum(rm.get_counts().values()) == 4000
    assert tvd(rm.get_counts(), ra.get_counts()) < 2 * tvd_bound(16, 4000)
    np.testing.assert_allclose(rm.data(0)["p"], ra.data(0)["p"], atol=0.04)
    md = rm.results[0].metadata
    if opts.get("shot_branching_max_branches") == 2:
        assert md["shot_branching"] == "fallback"
    elif not opts:
        assert md["shot_branching"] is True
