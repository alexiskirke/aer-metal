"""M5 harness: GPU time of fused / blocked op lists (no Qiskit backend overhead).

Streams one row per (family, n, variant): #ops, lowering+fusion+blocking ms,
GPU ms (median of reps, state reset between reps), max |amp diff| vs the
unblocked fused result.

  .venv/bin/python tools/bench_blocking.py --ns 20,24,26 --families qft,qv,random
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, "bench")
from bench_v1 import build  # noqa: E402

from aer_metal.blocking import BlockConfig, block_ops
from aer_metal.fusion import FusionConfig
from aer_metal.lowering import Lowerer
from aer_metal.ops import apply_op
from aer_metal.statevector import MetalStateVector

sys.path.insert(0, "tools")
from gpu_util import gpu_util  # noqa: E402

VARIANTS = {
    "raw": (False, None),
    "fused": (True, None),
    "f2+block12": (2, 12),
    "f3+block12": (3, 12),
    "f4+block12": (4, 12),
    "raw+block12": (False, 12),
    "fused+block12": (True, 12),
    "fused+block10": (True, 10),
    "f2+block12-nophase": (2, -12),
    "f2+block11": (2, 11),
    "f2+block10": (2, 10),
}


def gpu_time(sv, ops, reps):
    ts = []
    for _ in range(reps):
        sv.set_basis(0)
        sv._sv.synchronize()
        t = time.perf_counter()
        for op in ops:
            apply_op(sv, op)
        sv._sv.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="20,24,26")
    ap.add_argument("--families", default="qft,qv,random")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--fthresh", type=int, default=14, help="fusion threshold")
    a = ap.parse_args()
    print(f"{'family':<7}{'n':>3} {'variant':<15}{'ops':>6}{'lower_ms':>10}{'gpu_ms':>10}{'err':>10}{'gpu%':>6}",
          flush=True)
    for n in [int(x) for x in a.ns.split(",")]:
        sv = MetalStateVector(n)
        if a.threads:
            sv._sv.set_block_threads(a.threads)
        for fam in a.families.split(","):
            qc = build(fam, n)
            ref = None
            for v in a.variants.split(","):
                fus, bits = VARIANTS[v]
                t = time.perf_counter()
                mq = fus if fus is not True else 5
                ops = Lowerer(n, FusionConfig(enable=bool(fus), max_qubit=mq,
                                              threshold=a.fthresh)).lower(qc)
                if bits:
                    import aer_metal.blocking as bl
                    bl.USE_PHASE_SUM = bits > 0
                    ops = block_ops(ops, n, BlockConfig(max_bits=abs(bits)))
                    bl.USE_PHASE_SUM = True
                tl = time.perf_counter() - t
                util = gpu_util()
                g = gpu_time(sv, ops, a.reps)
                st = sv.to_numpy(copy=False)
                if ref is None:
                    ref = np.array(st)
                    err = 0.0
                else:
                    err = float(np.abs(st - ref).max())
                print(f"{fam:<7}{n:>3} {v:<15}{len(ops):>6}{tl*1e3:10.1f}{g*1e3:10.2f}{err:10.1e}{util:6d}",
                      flush=True)
        del sv


if __name__ == "__main__":
    main()
