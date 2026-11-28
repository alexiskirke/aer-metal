"""M3 benchmark v1: aer-metal (GPU, complex64) vs Aer CPU (double + single).

Streams one row per (family, n, backend) to stdout AND appends it to the CSV
immediately. Resumable: rows already in the CSV are skipped.

Timed run = transpiled circuit + save_probabilities([0]) (forces the whole
simulation, returns almost nothing).  Columns:
  wall_s     median wall time of backend.run(qc).result() over `reps` runs
  sim_s      the backend's own per-experiment time_taken (median); for metal
             this EXCLUDES lowering/fusion (Aer's includes its C++ fusion)
  lower_s    aer-metal only: Python lowering + fusion time (inside wall_s, not sim_s)
  fidelity   |<psi_backend|psi_aer_double>|^2 from an untimed save_statevector
             run (n <= --fid-max only)

Usage:
  .venv/bin/python bench/bench_v1.py --out bench/results_v1.csv \
      --families qft,qv,random --ns 10,12,...,30
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import qiskit_aer  # noqa: F401  (adds QuantumCircuit.save_*)
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, quantum_volume
from qiskit.circuit.random import random_circuit
from qiskit_aer import AerSimulator

from aer_metal import MetalSimulator, device_info

BASIS = ["u", "cx", "cp"]
COLUMNS = ["family", "n", "backend", "precision", "wall_s", "sim_s", "lower_s",
           "reps", "num_ops_in", "num_ops_backend", "fidelity", "timestamp", "gpu_util", "power"]


def power_state() -> str:
    """'ac' / 'battery' (+ ':lowpower' if powermode=1) from pmset, or 'unknown'."""
    import subprocess
    try:
        b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True,
                           timeout=5).stdout
        g = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return "unknown"
    src = "ac" if "AC Power" in b else ("battery" if "Battery Power" in b else "unknown")
    if any(l.split()[:2] == ["powermode", "1"] for l in g.splitlines()):
        src += ":lowpower"
    return src


def gpu_util() -> int:
    """GPU 'Device Utilization %' (IOAccelerator) or -1: another GPU user (a game)
    silently inflates GPU timings, so every row records it."""
    import re
    import subprocess
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return -1
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else -1


def wait_gpu_idle(max_util: int, timeout_s: float) -> int:
    """Poll until gpu_util() <= max_util (3 readings in a row) or timeout; return last."""
    t0 = time.time()
    ok = 0
    while True:
        u = gpu_util()
        ok = ok + 1 if 0 <= u <= max_util else 0
        if ok >= 3 or time.time() - t0 > timeout_s or u < 0:
            return u
        time.sleep(2)


def build(family: str, n: int) -> QuantumCircuit:
    if family == "qft":
        qc = QuantumCircuit(n)
        qc.h(range(n))  # non-trivial input
        qc.append(QFTGate(n), range(n))
    elif family == "qv":
        qc = quantum_volume(n, depth=n, seed=1234 + n)
    elif family == "random":
        qc = random_circuit(n, depth=20, max_operands=2, seed=4321 + n)
    else:
        raise ValueError(family)
    return transpile(qc, basis_gates=BASIS, optimization_level=0, seed_transpiler=0)


def make_backends():
    return {
        "metal": MetalSimulator(),
        "aer_double": AerSimulator(method="statevector", precision="double"),
        "aer_single": AerSimulator(method="statevector", precision="single"),
    }


def run_once(backend, qc):
    t = time.perf_counter()
    res = backend.run(qc, shots=1).result()
    wall = time.perf_counter() - t
    if not res.success:
        raise RuntimeError(f"run failed: {res.status}")
    r = res.results[0]
    md = r.metadata if isinstance(r.metadata, dict) else {}
    return wall, float(r.time_taken), md


def statevector(backend, qc) -> np.ndarray:
    q = qc.copy()
    q.save_statevector()
    res = backend.run(q, shots=1).result()
    return np.asarray(res.get_statevector(0), dtype=np.complex128)


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                done.add((row["family"], int(row["n"]), row["backend"]))
    return done


def prev_time(path, family, backend):
    """Largest-n wall time recorded so far for (family, backend)."""
    best = None
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                if row["family"] == family and row["backend"] == backend and row["wall_s"]:
                    n = int(row["n"])
                    if best is None or n > best[0]:
                        best = (n, float(row["wall_s"]))
    return best[1] if best else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/results_v1.csv")
    ap.add_argument("--families", default="qft,qv,random")
    ap.add_argument("--ns", default=",".join(str(n) for n in range(10, 31, 2)))
    ap.add_argument("--backends", default="metal,aer_double,aer_single")
    ap.add_argument("--fid-max", type=int, default=24)
    ap.add_argument("--skip-after", type=float, default=120.0,
                    help="skip a backend at larger n once one run took longer than this")
    ap.add_argument("--target-s", type=float, default=2.0,
                    help="repeat small runs until about this much time is spent (max 5 reps)")
    ap.add_argument("--gpu-idle", type=int, default=-1,
                    help="before each metal measurement wait until GPU utilisation <= this %% "
                         "(-1: don't wait)")
    ap.add_argument("--gpu-idle-timeout", type=float, default=600.0)
    ap.add_argument("--require-ac", action="store_true",
                    help="refuse to start unless on AC power (battery runs measured 5-13x slower)")
    ap.add_argument("--cooldown", type=float, default=0.0,
                    help="idle this many seconds before each Aer measurement and take ONE "
                         "rep (cold-CPU numbers; the CPU throttles within ~1 s of load)")
    args = ap.parse_args()

    families = args.families.split(",")
    ns = [int(x) for x in args.ns.split(",")]
    which = args.backends.split(",")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    meta_path = os.path.splitext(args.out)[0] + "_meta.json"
    if not os.path.exists(meta_path):
        with open(meta_path, "w") as f:
            json.dump({"gpu": device_info(), "cpu_count": os.cpu_count(),
                       "platform": platform.platform(), "machine": platform.machine(),
                       "python": sys.version, "qiskit_aer": qiskit_aer.__version__,
                       "basis": BASIS}, f, indent=1, default=str)

    if args.require_ac and not power_state().startswith("ac"):
        sys.exit(f"bench_v1: not on AC power ({power_state()}); refusing (--require-ac)")
    backends = make_backends()
    # warm-up: Metal kernel compile, Aer thread pool
    warm = build("random", 10)
    warm.save_probabilities([0])
    for name in which:
        run_once(backends[name], warm)

    done = load_done(args.out)
    new_file = not os.path.exists(args.out)
    f = open(args.out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    if new_file:
        w.writeheader()
        f.flush()
    print(f"{'family':7s} {'n':>3s} {'backend':11s} {'wall_s':>9s} {'sim_s':>9s} "
          f"{'lower_s':>8s} {'reps':>4s} {'ops':>6s} {'fidelity':>12s}", flush=True)

    for family in families:
        for n in ns:
            todo = [b for b in which if (family, n, b) not in done]
            if not todo:
                continue
            t = time.perf_counter()
            qc = build(family, n)
            t_build = time.perf_counter() - t
            print(f"# {family} n={n}: {len(qc.data)} ops after transpile "
                  f"(build+transpile {t_build:.1f} s)", flush=True)
            timed = qc.copy()
            timed.save_probabilities([0])
            ref = None
            if n <= args.fid_max:
                ref = statevector(backends["aer_double"], qc)
            for name in todo:
                pt = prev_time(args.out, family, name)
                row = {"family": family, "n": n, "backend": name,
                       "precision": "double" if name == "aer_double" else "single",
                       "num_ops_in": len(qc.data), "timestamp": time.strftime("%H:%M:%S")}
                if pt is not None and pt > args.skip_after:
                    row.update(wall_s="", sim_s="", reps=0, fidelity="skipped")
                else:
                    walls, sims, lowers = [], [], []
                    md = {}
                    if args.cooldown and name.startswith("aer"):
                        time.sleep(args.cooldown)
                    if name == "metal" and args.gpu_idle >= 0:
                        u = wait_gpu_idle(args.gpu_idle, args.gpu_idle_timeout)
                        if u > args.gpu_idle:
                            print(f"# WARNING: GPU still {u}% busy after "
                                  f"{args.gpu_idle_timeout:.0f} s; measuring anyway", flush=True)
                    row["gpu_util"] = gpu_util()
                    row["power"] = power_state()
                    while True:
                        wall, sim, md = run_once(backends[name], timed)
                        walls.append(wall)
                        sims.append(sim)
                        lowers.append(md.get("time_taken_lowering", 0.0))
                        if (len(walls) >= 5 or sum(walls) >= args.target_s
                                or (args.cooldown and name.startswith("aer"))):
                            break
                    row.update(wall_s=f"{statistics.median(walls):.6f}",
                               sim_s=f"{statistics.median(sims):.6f}",
                               lower_s=(f"{statistics.median(lowers):.6f}"
                                        if name == "metal" else ""),
                               reps=len(walls),
                               num_ops_backend=md.get("num_ops", ""))
                    if ref is not None:
                        if name == "aer_double":
                            row["fidelity"] = "1"
                        else:
                            psi = statevector(backends[name], qc)
                            fid = abs(np.vdot(ref, psi)) ** 2
                            row["fidelity"] = f"{fid:.10f}"
                w.writerow(row)
                f.flush()
                print(f"{family:7s} {n:3d} {name:11s} {row['wall_s'] or '-':>9s} "
                      f"{row['sim_s'] or '-':>9s} {row.get('lower_s') or '-':>8s} "
                      f"{row['reps']:4d} {str(row.get('num_ops_backend', '')):>6s} "
                      f"{row.get('fidelity', ''):>12s} gpu%={row.get('gpu_util', '')}", flush=True)
    f.close()


if __name__ == "__main__":
    main()
