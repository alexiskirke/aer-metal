# aer-metal usage

GPU quantum circuit simulator for Apple Silicon (Metal), ported from Qiskit Aer's
statevector simulator and its noise simulation (trajectories and density matrix). The GPU state is **complex64** (Apple GPUs have no FP64):
expect amplitude errors around 1e-7 to 1e-6 and fidelity ~1 - 1e-6 against Aer's
double precision.

## Install (editable, arm64)

    uv venv --python 3.12 .venv          # must be an arm64 Python
    ./tools/build.sh                      # builds the extension, installs editable

## As a Qiskit backend (drop-in for AerSimulator)

```python
from qiskit import transpile
from aer_metal import MetalSimulator

backend = MetalSimulator()                # instead of AerSimulator()
result = backend.run(transpile(qc, backend), shots=4096, seed_simulator=1).result()
counts = result.get_counts()
```

Transpiling is optional: any gate with a matrix (<= 10 qubits) or a
definition runs as-is. `unitary`, `diagonal`, `initialize`,
`state_preparation`, `mcx`, `mcphase` and all standard gates are native.

Supported:
- shots, `counts`, `memory=True`, `seed_simulator`, `parameter_binds`
- mid-circuit `measure`, `reset`, `if_test` / `if_else`, `while_loop`,
  `for_loop`, `switch`, `box`, `break_loop` / `continue_loop`, classical
  `Var`s and `store`
- Aer save instructions (import `qiskit_aer` first so the `QuantumCircuit.save_*`
  methods exist): `save_statevector`, `save_state`, `save_statevector_dict`,
  `save_probabilities(_dict)`, `save_amplitudes(_squared)`,
  `save_expectation_value(_variance)`, `save_density_matrix`, including the
  `pershot=` / `conditional=` variants
- Qiskit primitives via `BackendSamplerV2(backend=MetalSimulator())`
- options (Aer names): `method` (`automatic` (default), `statevector`,
  `density_matrix`), `noise_model`, `fusion_enable`, `fusion_threshold` (default
  `None`: 14 for the statevector, 7 for the density matrix, as in Aer),
  `fusion_max_qubit` (default `None`: statevector 2 when blocking is on, else 5 as in
  Aer; density matrix 2),
  `fusion_cost_factor` (1.8), `shot_branching_enable`,
  `shot_branching_max_branches`. Unknown Aer tuning options are ignored.
- aer-metal options: `blocking_enable` (True), `blocking_qubits` (12, max 12).
  With blocking on, each GPU threadgroup loads 2^12 amplitudes into its on-chip
  memory and applies every consecutive gate whose target qubits are among 12
  "local" qubits there. Controls and diagonal bits may be on any qubit. The
  whole run then costs one pass over the state instead of one per gate. Runs
  of diagonal phase gates (cp, cz, rz, s, t, ...) are applied together as a sum
  of phases (one `sincos` per amplitude, angles summed in float32). Turn it
  off with `blocking_enable=False` to get one GPU pass per (fused) gate, as in
  Aer's GPU path.

Not supported: `method` other than `automatic`, `statevector` and
`density_matrix`, `precision="double"`, legacy `c_if`, non-local noise errors
(these raise `NotImplementedError` or `ValueError`).

## Noise

```python
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
nm = NoiseModel()
nm.add_all_qubit_quantum_error(depolarizing_error(1e-3, 1), ["rz", "sx", "x"])
nm.add_all_qubit_quantum_error(depolarizing_error(1e-2, 2), ["cx"])
nm.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.02, 0.98]]))

backend = MetalSimulator(noise_model=nm)          # as AerSimulator(noise_model=nm)
counts = backend.run(transpile(qc, backend), shots=10000).result().get_counts()
```

- The `NoiseModel` is used as it is (no conversion). `transpile(qc, backend)` targets
  the noise model's basis gates, as with Aer.
- `method="automatic"` (default) follows Aer's rule: density matrix when the
  circuit has quantum errors, < 30 qubits, shots > 2^n and only instructions a
  density matrix supports; else statevector trajectories.
- `method="statevector"`: trajectories. Up to `batched_shots_gpu_max_qubits` (16)
  qubits, many trajectories share one GPU buffer (`batched_shots_gpu=True`,
  `batched_shots_gpu_max_batch=None` = from shots and a 512 MiB budget); control
  flow and larger circuits use shot branching. Counts do not depend on the batch
  size; they match Aer within shot noise but are not bit-identical for a seed.
- `method="density_matrix"`: exact probabilities, up to 16 qubits on a 128 GB
  machine. At 10-14 qubits it is often faster than trajectories even with fewer
  shots than 2^n (bench/RESULTS_n5.md). It also runs `initialize` (Aer rejects it).
- Result metadata: `method`, `noise` (`ideal` / `readout` / `kraus` / `circuit` /
  `superop`), `batched_shots`, `batch_size`, `batch_rounds`.
- Supported and unsupported noise features: README "Noise" and
  docs/NOISE_DESIGN.md.

## Statevector only

```python
from aer_metal import metal_statevector
sv = metal_statevector(qc)    # qiskit.quantum_info.Statevector (complex128 copy)
```

## Large states (31-33 qubits)

The state is one complex64 buffer: 2^n x 8 bytes (31 q = 16 GiB, 32 q = 32 GiB,
33 q = 64 GiB on a 128 GB M5 Max; 34 q does not fit). GPU memory *is* host RAM, so any
host copy competes with the state itself. aer-metal checks before every allocation
or copy and raises `MemoryError` with a hint rather than swapping:

- `metal_state_array(qc)` — final state as a read-only complex64 numpy array that
  *is* the GPU buffer (no copy). Use this instead of `metal_statevector` at 32-33 q
  (a complex128 `Statevector` of 33 qubits would need 128 GiB).
- `MetalStateVector.to_numpy(copy=False)` — the same zero-copy view.
- `save_statevector` returns a qiskit `Statevector` (complex128) when that fits, else a
  raw complex64 ndarray, else raises `MemoryError` (33 q). `save_amplitudes`,
  `save_probabilities`, `save_expectation_value` and counts work at every size.
- Measurement sampling of > 20 qubits: GPU sums over 4096-amplitude chunks, then a
  double-precision CPU scan of only the chunks that receive samples (the 33 q GHZ check,
  simulation + 2000 sampled shots, takes 4.7 s in total).
- Circuits with mid-circuit measurement/reset: shot branching needs spare states; when
  only one extra state fits (32 q) each shot starts from a GPU copy of the prefix; when
  none fits (33 q) each shot re-simulates the prefix in place (slower, correct).
- Close other memory-heavy apps first. A freed big state is returned to the OS lazily
  (a few seconds), so back-to-back 33 q runs in separate processes may need a pause.

Measured (M5 Max 128 GB; `tools/run_big.sh N`, analytic reference answers):
see `bench/RESULTS_m5_large.md` (e.g. QFT 33 q 10 s, QuantumVolume 33 q 35 s; without
blocking: `bench/RESULTS_m4_large.md`).

## How shots are run

- All measurements at the end: simulate once, sample the shots (Aer's
  measure-sampling optimisation). <= 20 measured qubits sample from GPU
  marginal probabilities, more from a double-precision scan of the state.
- Otherwise: the deterministic prefix is simulated once, then shots are
  *branched* (after Aer's shot_branching): each measurement splits a state by
  a multinomial draw, so GPU work scales with distinct measurement histories,
  not shots. If the branches would exceed 1/4 of the GPU working set (or
  4096), it falls back to one shot at a time from a GPU copy of the prefix
  (or, if no second state fits, re-simulating the prefix for every shot).
- `save_*` with subtype `single` (e.g. `save_statevector`) under branching
  holds the value of the last branch processed, not necessarily the last
  shot.
