"""M5 harness: per-kernel GPU time and achieved bandwidth.

For each kernel type and target-qubit placement, applies the op `reps` times
in one batch, synchronizes, and reports time per application and effective
bandwidth (every amplitude read + written once = 2 * 8 * 2^n bytes; mcx/cx
and mcphase touch only the controlled fraction). Streams one line per row.

  .venv/bin/python tools/profile_kernels.py --ns 26,28 --reps 20
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from scipy.stats import unitary_group

from aer_metal.statevector import MetalStateVector


def rand_u(k, seed=0):
    return unitary_group.rvs(1 << k, random_state=seed)


def cases(n):
    lo, hi = 0, n - 1
    yield "mat1 q0", lambda sv: sv.apply_matrix([lo], U1), 1.0
    yield "mat1 q_mid", lambda sv: sv.apply_matrix([n // 2], U1), 1.0
    yield "mat1 q_hi", lambda sv: sv.apply_matrix([hi], U1), 1.0
    yield "mat2 lo", lambda sv: sv.apply_matrix([0, 1], U2), 1.0
    yield "mat2 hi", lambda sv: sv.apply_matrix([hi - 1, hi], U2), 1.0
    yield "mat3 lo", lambda sv: sv.apply_matrix([0, 1, 2], U3), 1.0
    yield "mat4 lo", lambda sv: sv.apply_matrix([0, 1, 2, 3], U4), 1.0
    yield "mat5 lo", lambda sv: sv.apply_matrix([0, 1, 2, 3, 4], U5), 1.0
    yield "mat5 hi", lambda sv: sv.apply_matrix(list(range(hi - 4, hi + 1)), U5), 1.0
    yield "mat5 spread", lambda sv: sv.apply_matrix([0, n // 4, n // 2, 3 * n // 4, hi], U5), 1.0
    for k in range(6, 11):
        yield f"mat{k} lo", (lambda k: lambda sv: sv.apply_matrix(list(range(k)), UB[k]))(k), 1.0
        yield f"mat{k} hi", (lambda k: lambda sv: sv.apply_matrix(list(range(n - k, n)), UB[k]))(k), 1.0
    yield "diag1", lambda sv: sv.apply_diagonal([3], [1, 1j]), 1.0
    yield "diag5", lambda sv: sv.apply_diagonal([0, 1, 2, 3, 4], D5), 1.0
    yield "mcphase cp", lambda sv: sv.apply_mcphase([0, hi], 1j), 0.25
    yield "cx lo", lambda sv: sv.apply_mcx([0], 1), 0.5
    yield "cx hi", lambda sv: sv.apply_mcx([hi], hi - 1), 0.5


U1, U2, U3, U4, U5 = (rand_u(k, k) for k in range(1, 6))
UB = {k: rand_u(k, k) for k in range(6, 11)}
D5 = np.exp(1j * np.linspace(0, 3, 32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="26,28")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    print(f"{'n':>3} {'case':<14} {'ms/op':>9} {'GB/s':>8}", flush=True)
    for n in [int(x) for x in a.ns.split(",")]:
        sv = MetalStateVector(n)
        sv.apply_matrix([0], U1)  # warm pipelines
        sv._sv.synchronize()
        other = MetalStateVector(n)
        sv._sv.copy_from(other._sv); sv._sv.synchronize()
        t = time.perf_counter()
        for _ in range(a.reps):
            sv._sv.copy_from(other._sv)
        sv._sv.synchronize()
        dt = (time.perf_counter() - t) / a.reps
        print(f"{n:>3} {'blit copy':<14} {dt*1e3:9.3f} {2*8*(1<<n)/dt/1e9:8.1f}", flush=True)
        del other
        for name, fn, frac in cases(n):
            if a.only and a.only not in name:
                continue
            fn(sv)
            sv._sv.synchronize()
            t = time.perf_counter()
            for _ in range(a.reps):
                fn(sv)
            sv._sv.synchronize()
            dt = (time.perf_counter() - t) / a.reps
            gbs = 2 * 8 * (1 << n) * frac / dt / 1e9
            print(f"{n:>3} {name:<14} {dt*1e3:9.3f} {gbs:8.1f}", flush=True)
        del sv


if __name__ == "__main__":
    sys.exit(main())
