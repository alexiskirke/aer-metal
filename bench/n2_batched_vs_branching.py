"""N2 timing: batched GPU trajectories vs shot branching (with per-shot fallback).

Layered random circuits (rx, rz per qubit, cx brick), depth 5, measure all.
Noise: 'light' = depolarizing 1e-3 (1q) / 1e-2 (2q) + readout 2%; 'heavy' = thermal
relaxation T1 = 50 us, T2 = 30 us, 1q 50 ns / 2q 300 ns gates... scaled x20 + readout.
Streams one line per case.
"""
import sys
import time

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error

from aer_metal import MetalSimulator

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench_v1 import gpu_util, power_state, wait_gpu_idle  # noqa: E402


def layered(n, depth, seed=0):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n, n)
    for _ in range(depth):
        for q in range(n):
            qc.rx(float(rng.uniform(0, np.pi)), q)
            qc.rz(float(rng.uniform(0, np.pi)), q)
        for q in range(0, n - 1, 2):
            qc.cx(q, q + 1)
        for q in range(1, n - 1, 2):
            qc.cx(q, q + 1)
    qc.measure(range(n), range(n))
    return qc


def noise(kind):
    nm = NoiseModel()
    if kind == "light":
        nm.add_all_qubit_quantum_error(depolarizing_error(1e-3, 1), ["rx", "rz", "sx", "x"])
        nm.add_all_qubit_quantum_error(depolarizing_error(1e-2, 2), ["cx"])
    else:
        t1 = thermal_relaxation_error(50e3, 30e3, 1e3)
        t2 = thermal_relaxation_error(50e3, 30e3, 6e3)
        nm.add_all_qubit_quantum_error(t1, ["rx", "rz", "sx", "x"])
        nm.add_all_qubit_quantum_error(t2.expand(t2), ["cx"])
    nm.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.02, 0.98]]))
    return nm


UTIL = []  # gpu_util readings taken right before each timed run of the current row


def run(sim, qc, shots):
    UTIL.append(wait_gpu_idle(5, 120))  # another GPU user silently inflates timings
    t = time.perf_counter()
    r = sim.run(qc, shots=shots, seed_simulator=1).result()
    return time.perf_counter() - t, r.results[0].metadata


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = "--batched-only" in sys.argv
    ns = [int(x) for x in args[0].split(",")] if args else [3, 6, 10, 12, 14, 16]
    print("n,noise,shots,batched_s,branching_s,branch_mode,num_branches,aer_sv_s,"
          "gpu_util_max,power,timestamp", flush=True)
    for n in ns:
        qc = layered(n, 5)
        for kind in ("light", "heavy"):
            nm = noise(kind)
            for shots in (1000, 10000):
                # warm-up on the same circuit: Metal pipelines are compiled on first use
                MetalSimulator(noise_model=nm).run(qc, shots=64).result()
                UTIL.clear()
                tb, _ = run(MetalSimulator(noise_model=nm), qc, shots)
                if only:
                    tr, md, ta = float("nan"), {}, float("nan")
                else:
                    tr, md = run(MetalSimulator(noise_model=nm, batched_shots_gpu=False), qc, shots)
                    ta, _ = run(AerSimulator(noise_model=nm), qc, shots)
                print(f"{n},{kind},{shots},{tb:.3f},{tr:.3f},{md.get('shot_branching')},"
                      f"{md.get('num_branches')},{ta:.3f},{max(UTIL)},{power_state()},"
                      f"{time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
