"""Where does batched heavy-noise time go? Counts and times the host round trips
(StateVector.probabilities / batched_rdm / sample_batched) per run, with the batched
reset drawn on the host (GPU_RESET=False) and on the GPU (GPU_RESET=True).

    .venv/bin/python -u bench/n5b_reset_profile.py [n ...]    (default: 10 12 14)

Run with the GPU otherwise idle. Prints one line per (n, mode) as it finishes.
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from bench_n5 import build  # noqa: E402
from n2_batched_vs_branching import noise  # noqa: E402

import aer_metal.batched as bt  # noqa: E402
from aer_metal import MetalSimulator  # noqa: E402
from aer_metal.statevector import MetalStateVector  # noqa: E402

STATS = defaultdict(lambda: [0, 0.0])


def wrap(name):
    fn = getattr(MetalStateVector, name)

    def timed(self, *a, **k):
        t = time.perf_counter()
        try:
            return fn(self, *a, **k)
        finally:
            s = STATS[name]
            s[0] += 1
            s[1] += time.perf_counter() - t
    setattr(MetalStateVector, name, timed)


for nm_ in ("probabilities", "batched_rdm", "sample_batched", "apply_batched_reset"):
    wrap(nm_)


def main():
    ns = [int(x) for x in sys.argv[1:]] or [10, 12, 14]
    nm = noise("heavy")
    print("family,n,noise,shots,gpu_reset,wall_s,host_calls(count:seconds)", flush=True)
    for n in ns:
        qc = build("layered", n)
        for gpu in (False, True, False, True):  # alternate, keep the 2nd of each
            bt.GPU_RESET = gpu
            STATS.clear()
            sim = MetalSimulator(method="statevector", noise_model=nm)
            t = time.perf_counter()
            r = sim.run(qc, shots=1000, seed_simulator=1).result()
            wall = time.perf_counter() - t
            assert r.results[0].metadata.get("batched_shots") is True
            calls = " ".join(f"{k}={c}:{s:.3f}" for k, (c, s) in sorted(STATS.items()))
            print(f"layered,{n},heavy,1000,{gpu},{wall:.4f},{calls}", flush=True)


if __name__ == "__main__":
    main()
