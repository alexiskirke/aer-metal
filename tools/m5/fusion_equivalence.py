"""One-off M5 check: new NQubitFusion (per-qubit index scans) vs the pre-M5 implementation.
Needs the old fusion.py at /tmp/oldfus/old_fusion.py:
  git show aa60dfe:python/aer_metal/fusion.py | sed "s/from .ops import/from aer_metal.ops import/" > /tmp/oldfus/old_fusion.py
Result 2026-11-27: 135 cases, 2 structural differences (both: old fused a lone cx with a
global phase into a dense 2q mat; new folds the phase elsewhere), 0 wrong statevectors."""
import sys, numpy as np, copy
sys.path.insert(0, "/tmp/oldfus"); sys.path.insert(0, "bench")
import old_fusion
from aer_metal import fusion
from aer_metal.lowering import Lowerer
from aer_metal.fusion import FusionConfig
from qiskit.circuit.random import random_circuit
from qiskit import transpile
from qiskit.quantum_info import Statevector
from bench_v1 import build
bad = total = 0; svbad = 0
cases = []
for n in [3, 6, 9, 16, 20]:
    for seed in range(6):
        qc = random_circuit(n, 15, max_operands=3, seed=seed)
        if seed % 2: qc.barrier()
        qc.compose(random_circuit(n, 5, max_operands=2, seed=seed+100), inplace=True)
        cases.append((n, transpile(qc, basis_gates=['u','cx','cp','ccx','swap','rz'], optimization_level=0)))
    for fam in ['qft','qv','random']:
        cases.append((n, build(fam, n)))
def sig(ops):
    return [(o.kind, o.all_qubits) for o in ops if o.kind not in ('gphase',)]
from aer_metal.ops import apply_op
from aer_metal.statevector import MetalStateVector
for n, qc in cases:
    raw = Lowerer(n, FusionConfig(enable=False)).lower(qc)
    ref = Statevector(qc).data if n <= 9 else None
    for mq in [2, 3, 5]:
        a = fusion.fuse_circuit(copy.deepcopy(raw), n, FusionConfig(threshold=0, max_qubit=mq))
        try:
            b = old_fusion.fuse_circuit(copy.deepcopy(raw), n, old_fusion.FusionConfig(threshold=0, max_qubit=mq))
        except ValueError as e:
            b = None
        total += 1
        if b is not None and sig(a) != sig(b):
            bad += 1; print("DIFF", n, mq, len(a), len(b))
            sa, sb = sig(a), sig(b)
            k = next((i for i in range(min(len(sa), len(sb))) if sa[i] != sb[i]), min(len(sa), len(sb)))
            print("  new", sa[max(0,k-2):k+3]); print("  old", sb[max(0,k-2):k+3])
            print("  gphase new/old", sum(o.kind == "gphase" for o in a), sum(o.kind == "gphase" for o in b))
        if ref is not None:
            sv = MetalStateVector(n)
            for op in a: apply_op(sv, op)
            if np.abs(sv.to_numpy() - ref).max() > 1e-5: svbad += 1; print("SV BAD", n, mq)
print("cases", total, "structure differs", bad, "statevector wrong", svbad)
