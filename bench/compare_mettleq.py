"""Same-session statevector comparison: aer-metal vs MettleQ (github.com/MonitSharma/MettleQ).

Same circuits as bench/bench_v1.py (qft / Quantum Volume depth n / random depth 20; basis
u,cx,cp; optimization_level 0). Both run measure_all + shots=1 through their Qiskit
BackendV2 on the GPU in complex64; the order alternates per circuit. Waits for an idle GPU
and requires AC power; median of up to 5 reps (or about 2 s). Fidelity |<ref|psi>|^2 vs
Aer double, not renormalised. Streams rows to CSV; resumable.

  pip install aer-metal 'mettleq[sdk] @ git+https://github.com/MonitSharma/MettleQ' qiskit-aer
  python bench/compare_mettleq.py --out bench/results_mettleq_compare.csv
"""
import argparse, csv, os, re, statistics, subprocess, sys, time
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, quantum_volume
from qiskit.circuit.random import random_circuit
from qiskit_aer import AerSimulator
from mettleq.integrations.qiskit import MettleQBackend
from aer_metal import MetalSimulator

BASIS = ["u", "cx", "cp"]
COLS = ["family", "n", "backend", "wall_s", "reps", "num_ops", "fidelity", "timestamp", "gpu_util", "power", "error"]


def gpu_util():
    out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
                         capture_output=True, text=True).stdout
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else -1


def power():
    b = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "ac" if "AC Power" in b else "battery"


def wait_idle(maxu=10, timeout=900):
    t0, ok = time.time(), 0
    while time.time() - t0 < timeout:
        u = gpu_util()
        ok = ok + 1 if 0 <= u <= maxu else 0
        if ok >= 3:
            return u
        time.sleep(2)
    return gpu_util()


def build(family, n):
    if family == "qft":
        qc = QuantumCircuit(n); qc.h(range(n)); qc.append(QFTGate(n), range(n))
    elif family == "qv":
        qc = quantum_volume(n, depth=n, seed=1234 + n)
    else:
        qc = random_circuit(n, depth=20, max_operands=2, seed=4321 + n)
    return transpile(qc, basis_gates=BASIS, optimization_level=0, seed_transpiler=0)


def mettleq():
    return MettleQBackend(method="statevector", device="gpu", statevector_gpu_min_qubits=1)


def run_once(be, qc):
    t = time.perf_counter()
    res = be.run(qc, shots=1).result()
    return time.perf_counter() - t, res



def sv_of(name, be, qc, aer):
    if name == "aer_metal":
        q = qc.copy(); q.save_statevector()
        return np.asarray(be.run(q, shots=1).result().get_statevector(0), dtype=np.complex128)
    t = qc.copy(); t.measure_all()
    return np.asarray(be.run(t, shots=1, return_statevector=True).result().results[0].data.statevector,
                      dtype=np.complex128).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/results_mettleq_compare.csv")
    ap.add_argument("--ns", default="10,12,14,16,18,20,22,24,26,28,30")
    ap.add_argument("--families", default="qft,qv,random")
    ap.add_argument("--fid-max", type=int, default=24)
    ap.add_argument("--target-s", type=float, default=2.0)
    ap.add_argument("--mettleq-max-n", type=int, default=28)
    a = ap.parse_args()
    if power() != "ac":
        sys.exit("not on AC power")
    bes = {"aer_metal": MetalSimulator(), "mettleq": mettleq()}
    w0 = build("random", 10); w0.measure_all()
    for be in bes.values():
        run_once(be, w0)
    done = set()
    if os.path.exists(a.out):
        done = {(r["family"], r["n"], r["backend"]) for r in csv.DictReader(open(a.out))}
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline=""); w = csv.DictWriter(f, fieldnames=COLS)
    if new:
        w.writeheader(); f.flush()
    aer = AerSimulator(method="statevector", precision="double")
    k = 0
    for fam in a.families.split(","):
        for n in map(int, a.ns.split(",")):
            qc = build(fam, n); timed = qc.copy(); timed.measure_all()
            ref = None
            order = ["aer_metal", "mettleq"] if k % 2 == 0 else ["mettleq", "aer_metal"]; k += 1
            for name in order:
                if (fam, str(n), name) in done:
                    continue
                row = dict(family=fam, n=n, backend=name, num_ops=len(qc.data),
                           timestamp=time.strftime("%H:%M:%S"))
                if name == "mettleq" and n > a.mettleq_max_n:
                    row.update(error="not run (memory: see docs/REPORT.md section 10)")
                    w.writerow(row); f.flush(); print(row, flush=True); continue
                be = bes[name]
                row["gpu_util"] = wait_idle(); row["power"] = power()
                try:
                    walls = []
                    while True:
                        wall, res = run_once(be, timed); walls.append(wall)
                        if len(walls) >= 5 or sum(walls) >= a.target_s:
                            break
                    row.update(wall_s=f"{statistics.median(walls):.6f}", reps=len(walls))
                    if name == "mettleq":
                        for attr in ("last_execution_plans", "last_execution_selections",
                                     "last_statevector_preflights", "last_mps_diagnostics",
                                     "last_mps_accuracy_reports"):
                            getattr(be, attr).clear()
                    if n <= a.fid_max:
                        if ref is None:
                            q = qc.copy(); q.save_statevector()
                            ref = np.asarray(aer.run(q, shots=1).result().get_statevector(0), dtype=np.complex128)
                        psi = sv_of(name, be, qc, aer)
                        row["fidelity"] = f"{abs(np.vdot(ref, psi)) ** 2:.10f}"  # raw, not renormalised
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"[:300]
                w.writerow(row); f.flush(); print(row, flush=True)


if __name__ == "__main__":
    main()
