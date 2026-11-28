# Changelog

## 0.1.0a1 — first alpha

First public alpha release. Apple Silicon (arm64 macOS) only. The GPU state is complex64
only.

- Metal port of the Qiskit Aer GPU statevector kernels: dense 1–5-qubit matrices (up to
  10 qubits through a cached-matrix kernel), diagonals, multi-controlled
  X/Y/Z/phase/U/swap, permutations, initialize, norm/probability reductions, Pauli
  expectation values, measurement collapse and reset, and sampling.
- `MetalSimulator`, a Qiskit `BackendV2`: shots, counts, memory, seeds, parameter binds,
  Aer save instructions, mid-circuit measurement and reset, and control flow (`if_else`,
  `while_loop`, `for_loop`, `switch`, `box`, `store`) with Aer-style shot branching.
- A port of Aer's gate fusion (NQubitFusion and CostBasedFusion).
- Threadgroup-memory blocking: runs of gates on 12 local qubits are applied in one pass
  over the state, and runs of diagonal phase gates are summed into a single phase.
- Large states: up to 33 qubits in a single buffer on a 128 GB machine, with memory
  guards and zero-copy access to the state (`metal_state_array`,
  `MetalStateVector.to_numpy(copy=False)`).
- `metal_statevector(qc)` returns a `qiskit.quantum_info.Statevector`.

Not yet supported: noise models, double precision, legacy `c_if`.
