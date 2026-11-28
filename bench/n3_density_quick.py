"""N3 quick timing: metal density_matrix vs metal batched trajectories vs Aer
density_matrix on the N2 'heavy'/'light' layered circuits (best of 3, idle GPU).
Streams one line per case. The full N5 benchmark supersedes these numbers."""
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench_v1 import gpu_util, power_state, wait_gpu_idle  # noqa: E402
from n2_batched_vs_branching import layered, noise  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402

from aer_metal import MetalSimulator  # noqa: E402


def best(sim, qc, shots, reps=3):
    ts = []
    UTIL.append(wait_gpu_idle(5, 120))  # once per cell; the reps run back to back
    for _ in range(reps):
        t = time.perf_counter()
        r = sim.run(qc, shots=shots, seed_simulator=1).result()
        ts.append(time.perf_counter() - t)
    return min(ts), r.results[0].metadata


UTIL = []


def main():
    print("power", power_state(), "gpu_util", gpu_util(), flush=True)
    print(f"{'n':>3} {'noise':>6} {'shots':>6} {'metal_dm':>9} {'metal_traj':>10} "
          f"{'aer_dm':>8} {'aer_auto':>8} {'aer_auto_method':>15} max_gpu_util", flush=True)
    for n in (3, 6, 8, 10, 12):
        for kind in ("light", "heavy"):
            nm = noise(kind)
            qc = layered(n, 5)
            for shots in (1000, 10000):
                UTIL.clear()
                dm, md = best(MetalSimulator(method="density_matrix", noise_model=nm), qc, shots)
                assert md["method"] == "density_matrix"
                tr, _ = best(MetalSimulator(method="statevector", noise_model=nm), qc, shots)
                ad, _ = best(AerSimulator(method="density_matrix", noise_model=nm), qc, shots)
                aa, amd = best(AerSimulator(noise_model=nm), qc, shots)
                print(f"{n:>3} {kind:>6} {shots:>6} {dm:9.4f} {tr:10.4f} {ad:8.4f} {aa:8.4f} "
                      f"{amd['method']:>15} {max(UTIL)}", flush=True)


if __name__ == "__main__":
    main()
