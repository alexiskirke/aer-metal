"""M5 harness: per-gate cost INSIDE a block (one block op of G gates at n qubits).

Prints ms per block pass and the marginal ms per in-block gate (slope between
G=0-ish and G=Gmax), per gate type. Streams rows.
  .venv/bin/python tools/profile_block.py --n 26
"""
import argparse
import sys
import time

import numpy as np
from scipy.stats import unitary_group

sys.path.insert(0, "tools")
from gpu_util import gpu_util  # noqa: E402

from aer_metal.blocking import BlockConfig, block_ops
from aer_metal.ops import Op, apply_op
from aer_metal.statevector import MetalStateVector

U1 = unitary_group.rvs(2, random_state=1)
U2 = unitary_group.rvs(4, random_state=2)
U3 = unitary_group.rvs(8, random_state=3)
U4 = unitary_group.rvs(16, random_state=4)
U5 = unitary_group.rvs(32, random_state=4)


def gates(kind, G):
    out = []
    for g in range(G):
        q = g % 12
        if kind == "mat1":
            out.append(Op("mat", [q], U1, []))
        elif kind == "mat2":
            out.append(Op("mat", [q, (q + 5) % 12], U2, []))
        elif kind == "mat3":
            out.append(Op("mat", [q, (q + 5) % 12, (q + 7) % 12], U3, []))
        elif kind == "mat4":
            out.append(Op("mat", [q, (q + 3) % 12, (q + 5) % 12, (q + 8) % 12], U4, []))
        elif kind == "mat5":
            out.append(Op("mat", [q, (q + 2) % 12, (q + 5) % 12, (q + 7) % 12, (q + 9) % 12], U5, []))
        elif kind == "diag2":
            out.append(Op("diag", [q, 20], np.exp(1j * np.arange(4))))
        elif kind == "cp":
            out.append(Op("mcphase", [q, 20], 1j))
        elif kind == "cx":
            out.append(Op("mcx", [q], None, [(q + 1) % 12]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=26)
    ap.add_argument("--kinds", default="mat1,mat2,mat3,mat4,mat5,diag2,cp,cx")
    ap.add_argument("--G", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    n = a.n
    sv = MetalStateVector(n)
    print(f"{'kind':<7}{'G':>4}{'ms/pass':>10}{'ms/gate':>10}{'gpu%':>6}", flush=True)

    def t_of(ops):
        apply_op(sv, ops[0])
        sv._sv.synchronize()
        t = time.perf_counter()
        for _ in range(a.reps):
            for op in ops:
                apply_op(sv, op)
        sv._sv.synchronize()
        return (time.perf_counter() - t) / a.reps * 1e3

    for kind in a.kinds.split(","):
        b2 = block_ops(gates(kind, 2), n, BlockConfig())
        bG = block_ops(gates(kind, a.G), n, BlockConfig())
        assert len(b2) == 1 and len(bG) == 1 and bG[0].kind == "block", (len(b2), len(bG))
        t2, tG = t_of(b2), t_of(bG)
        print(f"{kind:<7}{a.G:>4}{tG:10.2f}{(tG - t2) / (a.G - 2):10.3f}{gpu_util():6d}  "
              f"(G=2: {t2:.2f} ms)", flush=True)


if __name__ == "__main__":
    main()
