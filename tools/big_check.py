"""M4 large-state checks with analytic references (no CPU simulator needed).

usage: python tools/big_check.py N [check ...]     checks: ghz qft prod all (default all)
Prints one JSON line per check as it finishes (streaming). Every check goes
through MetalSimulator (transpile + fusion + GPU), the path users run.

- ghz : H + CX chain + measure_all; counts must be only 0..0 / 1..1 (~50/50),
        plus save_amplitudes / save_expectation_value(Z..Z) / save_probabilities.
- qft : QFT|x> = sum_k e^{2 pi i x k / N} |k> / sqrt(N); amplitudes at sampled k
        (phases depend on every qubit) + 3-qubit marginal must be uniform.
- prod: random U3 on every qubit, RZZ layer on (j, j+1), CX chain 0->1->..->n-1.
        Amplitude of c = prod_j u_j[b_j] * prod_j rzz phase(b_j, b_j+1) with
        b_j = c_j ^ c_{j-1}; checked at sampled indices.
"""
from __future__ import annotations

import json
import math
import resource
import sys
import time

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import SparsePauliOp

import qiskit_aer  # noqa: F401  (save_* methods)
from aer_metal import MetalSimulator, _core


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS


def emit(**kw):
    kw["peak_rss_gib"] = round(rss_gib(), 2)
    kw["gpu_alloc_gib"] = round(_core.allocated_bytes() / 2**30, 2)
    print(json.dumps(kw), flush=True)


def sample_indices(n: int, rng, k: int = 24) -> list[int]:
    idx = {0, (1 << n) - 1, 1, 1 << (n - 1)}
    idx |= {int(x) for x in rng.integers(0, 1 << n, size=k, dtype=np.uint64)}
    return sorted(idx)


def run(qc, shots=0, seed=1):
    t = time.perf_counter()
    res = MetalSimulator().run(qc, shots=shots, seed_simulator=seed).result()
    return res, time.perf_counter() - t


def check_ghz(n: int, rng):
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    qc.save_amplitudes([0, (1 << n) - 1, 1, 1 << (n - 1)], label="amp")
    qc.save_expectation_value(SparsePauliOp("Z" * n), list(range(n)), label="zz")
    qc.save_probabilities([0, n // 2, n - 1], label="p")
    qc.measure_all()
    shots = 2000
    res, wall = run(qc, shots=shots)
    d = res.data(0)
    counts = res.get_counts()
    r = 2 ** -0.5
    amp_err = float(np.max(np.abs(np.asarray(d["amp"]) - [r, r, 0, 0])))
    want_p = np.zeros(8)
    want_p[0] = want_p[7] = 0.5
    p_err = float(np.max(np.abs(np.asarray(d["p"]) - want_p)))
    zz_want = 1.0 if n % 2 == 0 else 0.0
    ok_counts = set(counts) <= {"0" * n, "1" * n} and abs(counts.get("0" * n, 0) - shots / 2) < 4 * math.sqrt(shots) / 2
    ok = amp_err < 1e-5 and p_err < 1e-5 and abs(d["zz"] - zz_want) < 1e-4 and ok_counts
    emit(check="ghz", n=n, ok=bool(ok), wall_s=round(wall, 2), amp_err=amp_err, p_err=p_err,
         zz=float(d["zz"]), counts={k[:4] + "..": v for k, v in counts.items()},
         time_taken=res.results[0].metadata.get("time_taken"))
    return ok


def check_qft(n: int, rng):
    N = 1 << n
    x = int(rng.integers(0, N, dtype=np.uint64))
    ks = sample_indices(n, rng)
    qc = QuantumCircuit(n)
    for q in range(n):
        if (x >> q) & 1:
            qc.x(q)
    qc.append(QFTGate(n), range(n))
    qc.save_amplitudes(ks, label="amp")
    qc.save_probabilities([0, n // 2, n - 1], label="p")
    res, wall = run(qc)
    d = res.data(0)
    # exact phase: (x*k mod N)/N in integers to avoid float loss at n=33
    want = np.array([np.exp(2j * np.pi * ((x * k) % N) / N) for k in ks]) / math.sqrt(N)
    got = np.asarray(d["amp"])
    rel = float(np.max(np.abs(got - want)) * math.sqrt(N))  # error relative to |amp|
    p_err = float(np.max(np.abs(np.asarray(d["p"]) - 1 / 8)))
    ok = rel < 1e-3 and p_err < 1e-5
    emit(check="qft", n=n, ok=bool(ok), wall_s=round(wall, 2), x=x, rel_amp_err=rel,
         p_err=p_err, time_taken=res.results[0].metadata.get("time_taken"))
    return ok


def check_prod(n: int, rng):
    th, ph, la = (rng.uniform(0, 2 * np.pi, n) for _ in range(3))
    gam = rng.uniform(0, 2 * np.pi, n - 1)
    qc = QuantumCircuit(n)
    us = []
    for q in range(n):
        qc.u(th[q], ph[q], la[q], q)
        # U(th,ph,la)|0> = [cos(th/2), e^{i ph} sin(th/2)]
        us.append(np.array([np.cos(th[q] / 2), np.exp(1j * ph[q]) * np.sin(th[q] / 2)]))
    for q in range(n - 1):
        qc.rzz(gam[q], q, q + 1)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    ks = sample_indices(n, rng)
    qc.save_amplitudes(ks, label="amp")
    qc.save_probabilities([0], label="p0")
    res, wall = run(qc)
    d = res.data(0)

    def amp(c: int) -> complex:
        b = [((c >> j) & 1) ^ (((c >> (j - 1)) & 1) if j else 0) for j in range(n)]
        a = complex(1.0)
        for j in range(n):
            a *= us[j][b[j]]
        for j in range(n - 1):
            z = (1 - 2 * b[j]) * (1 - 2 * b[j + 1])
            a *= np.exp(-1j * gam[j] / 2 * z)
        return a

    want = np.array([amp(k) for k in ks])
    got = np.asarray(d["amp"])
    scale = float(np.max(np.abs(want)))
    err = float(np.max(np.abs(got - want)))
    rel = err / scale if scale else err
    p0_want = abs(us[0][0]) ** 2  # qubit 0 untouched by the CX chain (control only)
    p0_err = float(abs(d["p0"][0] - p0_want))
    ok = rel < 1e-3 and p0_err < 1e-5
    emit(check="prod", n=n, ok=bool(ok), wall_s=round(wall, 2), rel_amp_err=rel,
         max_abs_amp=scale, p0_err=p0_err, time_taken=res.results[0].metadata.get("time_taken"))
    return ok


def check_dyn(n: int, rng, shots: int = 4):
    """GHZ, mid-circuit measure q0, reset q0, if c0==1: X q0, measure all.
    Final outcome is 0..0 or 1..1 and must agree with the mid-circuit bit.
    Exercises the non-sampling path: shot branching when >= 2 spare states fit,
    else per-shot from a GPU copy of the prefix, else (33 q) re-simulating the
    prefix in place for every shot."""
    from qiskit import ClassicalRegister, QuantumRegister
    qr, mid, fin = QuantumRegister(n), ClassicalRegister(1, "mid"), ClassicalRegister(n, "fin")
    qc = QuantumCircuit(qr, mid, fin)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    qc.measure(0, mid[0])
    qc.reset(0)
    with qc.if_test((mid[0], 1)):
        qc.x(0)
    qc.measure(qr, fin)
    res, wall = run(qc, shots=shots, seed=7)
    counts = res.get_counts()
    good = {"0" * n + " 0", "1" * n + " 1"}
    md = res.results[0].metadata
    ok = set(counts) <= good and sum(counts.values()) == shots
    emit(check="dyn", n=n, ok=bool(ok), wall_s=round(wall, 2), shots=shots,
         counts={k[:3] + ".." + k[-3:]: v for k, v in counts.items()},
         shot_branching=md.get("shot_branching"), prefix_copy=md.get("prefix_copy"),
         num_branches=md.get("num_branches"), time_taken=md.get("time_taken"))
    return ok


CHECKS = {"ghz": check_ghz, "qft": check_qft, "prod": check_prod, "dyn": check_dyn}


def reclaimable_gib() -> float:
    """free + inactive + speculative + purgeable pages (vm_stat), in GiB."""
    import re
    import subprocess
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    pg = {k: int(v) for k, v in re.findall(r"Pages (\w+):\s+(\d+)", out)}
    keys = ("free", "inactive", "speculative", "purgeable")
    return sum(pg.get(k, 0) for k in keys) * page / 2**30


MARGIN_GIB = 8.0


def main(argv):
    n = int(argv[1])
    need = (8 << n) / 2**30 + MARGIN_GIB
    have = reclaimable_gib()
    t0 = time.time()
    while have < need and time.time() - t0 < 90:  # a just-freed big state is released lazily
        time.sleep(3)
        have = reclaimable_gib()
    if have < need:
        emit(check="skip", n=n, ok=False, reason=f"reclaimable {have:.1f} GiB < {need:.1f} GiB")
        return 2
    names = argv[2:] or ["all"]
    if names == ["all"]:
        names = list(CHECKS)
    rng = np.random.default_rng(1000 + n)
    emit(check="start", n=n, device=_core.device_info()["name"], checks=names)
    ok = all([CHECKS[c](n, rng) for c in names])
    emit(check="end", n=n, ok=bool(ok))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
