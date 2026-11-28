# Changelog

## 0.2.0a1 — noise

Noise simulation, ported from Qiskit Aer's noise stack. Same platform and precision as
0.1 (Apple Silicon, complex64 on the GPU).

- `MetalSimulator(noise_model=...)` takes a `qiskit_aer.noise.NoiseModel` as it is:
  all-qubit and qubit-specific quantum errors on any gate name or label, on `measure` and
  on `reset`; readout errors on one or several qubits; `NoiseModel.from_backend(...)`
  including relaxation on `delay`. Errors are inserted where Aer inserts them.
- Quantum errors made of unitary circuits, Pauli, reset and Kraus terms, and all of
  `qiskit_aer.noise`'s standard errors, plus `PauliError` and `PauliLindbladError`.
  `QuantumError.to_instruction()`, `kraus` and `superop` instructions work in circuits,
  with or without a noise model.
- Statevector trajectories, as in Aer: unitary-mixture errors are sampled as gates, and
  Kraus errors use Aer's norm-based sampling (probabilities from a GPU reduced density
  matrix). Shot branching splits the shots between sampled outcomes. Readout errors are
  applied to the sampled bits.
- Batched GPU trajectories, after Aer's batched-shots executor: up to
  `batched_shots_gpu_max_qubits` (default 16) qubits, many trajectories of one circuit sit
  in one buffer and each operation is a single dispatch over all of them. Options
  `batched_shots_gpu` (default on), `batched_shots_gpu_max_qubits`,
  `batched_shots_gpu_max_batch` (default: chosen from the shot count and a 512 MiB budget).
  Batched circuits may contain mid-circuit measurement, reset, `initialize` and
  `state_preparation`; control flow runs with shot branching instead.
  Result metadata reports `batched_shots`, `batch_size` and `batch_rounds`. Counts do not
  depend on the batch size, but they are not bit-identical to Aer's for the same seed.
- `method="density_matrix"`: the density matrix as a 2n-qubit vector on the GPU, gates as
  superoperators or as U and conj(U), noise as superoperators, superoperator fusion.
  Up to half the statevector limit: 16 qubits on a 128 GB machine.
- `method="automatic"` is now the default, as in Aer. It follows Aer's rule: the density
  matrix when the circuit has quantum errors, fewer than 30 qubits, more shots than 2^n,
  and nothing a density matrix cannot run; otherwise the statevector.
- `fusion_threshold` and `fusion_max_qubit` default to `None`, meaning a value per method
  (statevector: threshold 14, max 2 with blocking or 5 without; density matrix:
  threshold 7, max 2).
- In batched trajectories, a reset (including the reset terms of relaxation errors) draws
  its outcome on the GPU, with no round trip to the host. With thermal-relaxation noise on
  every gate this made batched runs 1.8–37x faster at 6–16 qubits. The outcome
  probabilities are float32 GPU sums.
- Fixed: a circuit with more than 64 live branch states (shot branching) hung in 0.1.

Not yet supported: non-local quantum errors, errors on more than 5 qubits with the
density matrix, `precision="double"`, legacy `c_if`. These raise `NotImplementedError`.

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
