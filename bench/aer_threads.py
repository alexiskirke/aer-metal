"""Aer CPU thread scaling check (is Aer's multithreading effective on this Mac?)."""
import sys, time
sys.path.insert(0, "bench")
from bench_v1 import build
from qiskit_aer import AerSimulator
n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
qc = build("qft", n); qc.save_probabilities([0])
for th in (1, 2, 6, 12, 18):
    sim = AerSimulator(method="statevector", precision="double", max_parallel_threads=th)
    sim.run(qc, shots=1).result()  # warm
    t = time.perf_counter(); r = sim.run(qc, shots=1).result(); w = time.perf_counter() - t
    print(f"qft n={n} threads={th:2d} wall={w:.3f}s parallel_state_update="
          f"{r.results[0].metadata.get('parallel_state_update')}", flush=True)
