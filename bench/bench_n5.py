"""N5 noisy-simulation benchmark: aer-metal vs Qiskit Aer, with noise.

Circuits (pre-transpiled once to rz/sx/x/cx + measure-all, so every backend runs the
identical circuit and transpilation is not timed):
  layered  rx/rz on every qubit + cx brick, depth 5 (the N2/N3 circuit)
  qv       quantum_volume(n, depth=5)
  qft      H on all, QFT, measure
Noise: light = depolarizing 1e-3 (1q) / 1e-2 (2q) + 2 % readout;
       heavy = thermal relaxation (T1 50 us, T2 30 us, 1q 1 us / 2q 6 us) + 2 % readout.
Backends: metal_batched (statevector, batched GPU trajectories), metal_branching
(statevector, batched_shots_gpu=False: shot branching / per-shot), metal_dm
(density_matrix), aer_sv_double / aer_sv_single (statevector trajectories),
aer_dm_double / aer_dm_single (density_matrix).

Protocol (as M5): refuses to run off AC power (--require-ac); waits for an idle GPU
(gpu_util <= 5 %, 3 readings in a row) before each metal cell and records the reading;
before each Aer cell sleeps min(cooldown, previous Aer run's wall time) so long Aer runs
start on a cool CPU; records power state per row. Reps run back to back: best of 3 for
runs under 2 s, else one run.
Budget: a (circuit, noise, shots, backend) series stops once the predicted time at the
next n (last time x growth^dn, growth 2/qubit statevector, 4/qubit density matrix)
exceeds --budget seconds; skipped cells get a row with status=skipped.
Streams one CSV row per cell (flushes), resumable (cells already in the CSV are skipped).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, quantum_volume
from qiskit_aer import AerSimulator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_v1 import gpu_util, power_state, wait_gpu_idle  # noqa: E402
from n2_batched_vs_branching import layered, noise  # noqa: E402

from aer_metal import MetalSimulator  # noqa: E402

BASIS = ["rz", "sx", "x", "cx"]
COLUMNS = ["family", "n", "noise", "shots", "backend", "status", "wall_s", "reps", "method",
           "detail", "num_ops", "gpu_util_max", "power", "timestamp"]
BACKENDS = ["metal_batched", "metal_branching", "metal_dm",
            "aer_sv_double", "aer_sv_single", "aer_dm_double", "aer_dm_single"]


def build(family: str, n: int) -> QuantumCircuit:
    if family == "layered":
        qc = layered(n, 5)
    else:
        if family == "qv":
            qc = quantum_volume(n, depth=5, seed=1234 + n)
        elif family == "qft":
            qc = QuantumCircuit(n)
            qc.h(range(n))
            qc.append(QFTGate(n), range(n))
        else:
            raise ValueError(family)
        qc.measure_all()
    return transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=0)


def make(name: str, nm):
    if name == "metal_batched":
        return MetalSimulator(method="statevector", noise_model=nm)
    if name == "metal_branching":
        return MetalSimulator(method="statevector", noise_model=nm, batched_shots_gpu=False)
    if name == "metal_dm":
        return MetalSimulator(method="density_matrix", noise_model=nm)
    method = "statevector" if "_sv_" in name else "density_matrix"
    prec = "double" if name.endswith("double") else "single"
    return AerSimulator(method=method, precision=prec, noise_model=nm)


def growth(name: str) -> float:
    return 4.0 if "dm" in name else 2.0


def detail(md: dict) -> str:
    keys = ["batched_shots", "batch_size", "batch_rounds", "shot_branching", "num_branches",
            "batched_shots_optimization", "parallel_shots"]
    return ";".join(f"{k}={md[k]}" for k in keys if k in md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/results_n5.csv")
    ap.add_argument("--ns", default="6,8,10,12,14,16,18,20,22,24")
    ap.add_argument("--families", default="layered,qv,qft")
    ap.add_argument("--noises", default="light,heavy")
    ap.add_argument("--shots", default="1000,10000")
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--cooldown", type=float, default=45.0)
    ap.add_argument("--max-dm-qubits", type=int, default=16)
    ap.add_argument("--require-ac", action="store_true")
    args = ap.parse_args()
    if args.require_ac and not power_state().startswith("ac"):
        sys.exit(f"bench_n5: not on AC power ({power_state()}); refusing (--require-ac)")

    done, last, hist = set(), {}, {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            for r in csv.DictReader(f):
                key = (r["family"], r["noise"], int(r["shots"]), r["backend"])
                done.add(key + (int(r["n"]),))
                if r["status"] == "ok":
                    last[key] = (int(r["n"]), float(r["wall_s"]))
                elif r["status"] == "skipped":
                    last[key] = (int(r["n"]), float("inf"))
                if key in last and last[key][0] == int(r["n"]):
                    hist.setdefault(key, {})[int(r["n"])] = last[key]
    new = not os.path.exists(args.out)
    f = open(args.out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    if new:
        w.writeheader()
        f.flush()
    print(",".join(COLUMNS), flush=True)
    ns = [int(x) for x in args.ns.split(",")]
    last_aer = 0.0
    warmed = set()
    for family in args.families.split(","):
        for n in ns:
            qc = build(family, n)
            for kind in args.noises.split(","):
                nm = noise(kind)
                for shots in (int(s) for s in args.shots.split(",")):
                    for name in args.backends.split(","):
                        key = (family, kind, shots, name)
                        if key + (n,) in done:
                            continue
                        row = {"family": family, "n": n, "noise": kind, "shots": shots,
                               "backend": name, "num_ops": qc.size(), "power": power_state(),
                               "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
                        prev = last.get(key)
                        if prev and prev[0] >= n:  # re-run of a smaller n: predict from below
                            prev = hist.get(key, {}).get(max((m for m in hist.get(key, {})
                                                             if m < n), default=None))
                        too_big = "dm" in name and n > args.max_dm_qubits
                        if too_big or (prev and prev[1] * growth(name) ** (n - prev[0]) > args.budget):
                            row.update(status="skipped", detail="over budget" if not too_big
                                       else f"dm > {args.max_dm_qubits} q")
                            last[key] = (n, float("inf"))
                        else:
                            if name.startswith("metal") and (kind, name) not in warmed:
                                # compile Metal pipelines once per noise/backend kind
                                make(name, nm).run(build(family, 4), shots=64).result()
                                warmed.add((kind, name))
                            times, md = [], {}
                            if name.startswith("aer"):
                                if args.cooldown:
                                    time.sleep(min(args.cooldown, last_aer))
                                util = [gpu_util()]
                            else:
                                util = [wait_gpu_idle(5, 120)]  # once per cell
                            for rep in range(3):
                                sim = make(name, nm)
                                t = time.perf_counter()
                                res = sim.run(qc, shots=shots, seed_simulator=1).result()
                                dt = time.perf_counter() - t
                                if name.startswith("aer"):
                                    last_aer = dt
                                times.append(dt)
                                md = res.results[0].metadata
                                if dt >= 2.0:
                                    break
                            row.update(status="ok", wall_s=f"{min(times):.4f}", reps=len(times),
                                       method=md.get("method", ""), detail=detail(md),
                                       gpu_util_max=max(util))
                            last[key] = (n, min(times))
                        w.writerow(row)
                        f.flush()
                        print(",".join(str(row.get(c, "")) for c in COLUMNS), flush=True)


if __name__ == "__main__":
    main()
