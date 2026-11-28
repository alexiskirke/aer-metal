# Noise simulation in aer-metal 0.2 — design

aer-metal 0.2 runs `qiskit_aer.noise.NoiseModel` objects on the Apple GPU. The goal is
that `MetalSimulator(noise_model=nm)` gives results statistically indistinguishable from
`AerSimulator(noise_model=nm)`, by porting Aer's noise algorithms rather than inventing
new ones. This document maps each Aer component (Qiskit Aer, commit cb25c05) to its
aer-metal counterpart and lists exactly what is supported.

Random-number streams are not Aer's (Aer uses per-shot `std::mt19937_64` engines; aer-metal
uses NumPy `Generator`s seeded from `seed_simulator`). Results for the same seed are
therefore *not* bit-identical to Aer's, only equal in distribution. Within aer-metal a fixed
`seed_simulator` gives reproducible results.

## 1. Reading the noise model (Python)

| Aer | aer-metal |
|---|---|
| `NoiseModel::load_from_json` (`src/noise/noise_model.hpp`) reading `NoiseModel.to_dict()` | `noise.compile_noise_model(nm)` reads the Python object directly: `_default_quantum_errors`, `_local_quantum_errors`, `_default_readout_error`, `_local_readout_errors` (the same data `to_dict()` serialises) |
| `local_quantum_error_table_[label][qubits]`, default under key `""` | `NoiseTable.quantum[label]` → `{qubits tuple or None: [CompiledError]}` |
| lookup key = instruction label if set, else name (`aer_compiler.py` passes `label if label else name`) | same: `op.label or op.name` at lowering time |
| qubit-specific entry wins over the all-qubit entry | same |
| `measure`/`reset` on several qubits with only 1-qubit entries: one lookup per qubit | same |
| errors on `measure` are applied **before** the measurement (`set_errors_before`), all other errors **after** the op | same |
| `readout_error_table_`: joint entry for the measured qubits, else one per qubit, default fallback | same |
| `QuantumChannelInstruction` in a circuit (`error.to_instruction()`) → `qerror_loc` + all-qubit error (`aerbackend._assemble_noise_model`) | lowered straight to a noise op at that position |
| custom noise passes (`noise_model._pass_manager()`, e.g. relaxation on `delay`) run before execution | the same pass manager is run on circuits containing `delay` |
| simulator basis gates = method gates ∩ `noise_model.basis_gates` (`AerSimulator._basis_gates`) | the backend `Target` is restricted the same way when a noise model is set, so `transpile(qc, backend)` lands gates on the noisy names |

### Compiled error (`QuantumError` → `CompiledError`)

Each `QuantumError` / `PauliError` is a list of `(probability, circuit)` terms
(`QuantumError::set_circuits`). Terms are compiled once into aer-metal `Op` lists on error-local
qubits 0..k-1; at use they are remapped to the gate's qubits (`sample_noise_circuits`).
Instructions allowed in error circuits: any gate with a matrix (`id`, `x`, `y`, `z`, `pauli`,
`unitary`, standard gates), `reset`, `kraus`. Each compiled error also carries:

- `pauli_only` — every term is a product of Paulis (fast path, `check_pauli_only` in
  `batch_shots_executor.hpp`), stored as per-term `(x_mask, z_mask, num_y)`;
- `has_kraus` — some term contains a non-unitary Kraus instruction (decides Aer's "kraus"
  noise method below);
- `superop` — the channel's superoperator (`QuantumError::compute_superoperator`), computed
  with `qiskit.quantum_info.SuperOp(error.to_quantumchannel())`, column-stacking convention
  identical to Aer's;
- `kraus` — the canonical Kraus set (`compute_kraus` → `Utils::superop2kraus`), computed with
  `qiskit.quantum_info.Kraus(SuperOp)` (Choi eigen-decomposition). Any Kraus set of the same
  channel gives the same trajectory statistics.

`PauliLindbladError` (`"plerror"`, `set_generators`) is ported with Aer's generator sampling
(`sample_noise_generators`): each generator fires independently with probability
`1 - (0.5 + 0.5 exp(-2 r))` and the fired Paulis are multiplied.

`ReadoutError` → assignment matrix `P[actual][reported]` (`ReadoutError::set_probabilities`),
applied to the classical bits exactly like `ClassicalRegister::apply_roerror`.

## 2. Which noise method runs (`CircuitExecutor::run_circuit_with_sampled_noise`)

Aer picks, per circuit:

1. **ideal** noise model → ordinary simulation (measure sampling allowed);
2. **readout errors only** → ordinary simulation; readout errors are applied per shot to the
   sampled classical bits (measure sampling still allowed, `circuit_executor.hpp` roerror path);
3. **density_matrix** method → every error becomes one superoperator op (`Method::superop`);
4. **statevector** and the noise model contains a non-unitary Kraus term → every error becomes one
   Kraus op (`Method::kraus`, canonical Kraus of the *whole* error), applied by norm-based
   sampling in each trajectory;
5. otherwise (unitary mixtures, Paulis, resets) → **runtime circuit sampling**: at each noisy
   op every shot draws one term of each error (`sample_noise_at_runtime`).

aer-metal implements the same decision with the same rule and reports it in
`result.metadata["noise"]` (`"ideal" | "readout" | "superop" | "kraus" | "circuit"`), like Aer.

## 3. Trajectories on one GPU state (milestone N1)

| Aer | aer-metal |
|---|---|
| `QuantumError::sample_noise_circuits` (`rng.rand_int(probabilities_)`) | per branch: multinomial over the error's terms for the branch's shots |
| `Branch::apply_runtime_noise_sampling` (`shot_branching.hpp`): shots with the same sampled noise share a branch | the existing shot-branching interpreter (`executor.py`) splits a branch by the multinomial draw; shots that drew the identity term stay on the original state (no copy) |
| `State::apply_kraus` (`statevector_state.hpp`): `p_j = ‖K_j ψ‖²` via `qreg.norm(qubits, K_j)`, accumulate until `> r`, apply `K_j/√p_j`; last op from `1 - Σ` | same algorithm; `p_j` from a new GPU reduction kernel `norm_mat` (‖Mψ‖² without writing ψ). With shot branching: all `p_j` once per branch, multinomial split (Aer's `Executor::apply_kraus(Branch&, …)`) |
| reset inside an error term: measure + conditional X (`apply_reset`) | the existing `reset` path |
| `ClassicalRegister::apply_roerror` | `classical.apply_roerror` on the branch's classical state; vectorised over shots when outcomes are sampled at the end |
| measure sampling at the end of a branch (`shot_branching_sampling_enable`) | a branch whose remaining ops are only measures / readout errors / barriers samples all its shots from one probability vector instead of collapsing into one state per outcome |

Noisy ops are fusion barriers: the fusion pass only merges runs of noise-free gates (in a
noisy circuit almost every gate is a noise location, so this costs little). Cache blocking
(`blocking.py`) is applied to the same noise-free runs.

## 4. Batched trajectories (milestone N2)

| Aer | aer-metal (`batched.py`) |
|---|---|
| `BatchShotsExecutor` (`batch_shots_executor.hpp`): many shots' states in one device buffer, one kernel launch per op over all of them (enabled by `batched_shots_gpu`, up to `batched_shots_gpu_max_qubits`) | `Batch`: `B = 2^b` trajectories of an `n`-qubit circuit stored as one `(n + b)`-qubit statevector; trajectory `s` = the high `b` bits of the index. The deterministic prefix is simulated once and tiled into every trajectory (`tile_copy`). Every unitary kernel of v0.1 (incl. fused and cache-blocked ops) applies a gate on qubit `q < n` to all `B` trajectories in one dispatch, unchanged |
| `apply_batched_pauli_ops` / `batched_pauli_func`: per-state `(x_max, num_y, x_mask, z_mask)` parameters, one launch | kernel `bpauli`: per-trajectory `(x, z, phase)`; Pauli errors (incl. `PauliError`, `PauliLindbladError` generators) are sampled on the host per trajectory and applied in one dispatch |
| non-Pauli noise terms: `apply_batched_noise_ops` groups states that drew the same term | unitary terms: each term is pre-multiplied into one matrix; kernel `bmat` applies `table[idx[s]]` per trajectory (one dispatch for all terms, `idx = -1` = identity). Terms with a reset / Kraus instruction run as masked sub-programs, one per term, in a fixed order |
| `apply_batched_kraus`: per-state norm reductions, per-state random number, conditional matrix application | kernel `brdm_partial` gives every trajectory's reduced density matrix in one pass; `p_sj = Tr(K_j ρ_s K_j†)` on the host; `bmat` applies `K_j / sqrt(p_sj)` per trajectory |
| batched measure / reset (`apply_batched_measure`) | one sampled basis index per trajectory (`sample_batched`, double-precision scan of the trajectory's slice), kernel `bproject` keeps the outcome, `bpauli` renormalises (and for reset flips the measured 1-bits back to 0) |
| final measure sampling | the final measures / readout errors are sampled from one `sample_batched` call: one index per trajectory |
| | `B` = the shot count rounded up to a power of two, at most 2^14 and at most 2^26 amplitudes (512 MiB) per batch; the circuit runs `⌈shots/B⌉` rounds |

**Random numbers.** Each trajectory has its own counter-based stream: uniform number `k` of the
trajectory with shot index `s` is `splitmix64(key_s + k·γ)`, `key_s` a mix of the run's seed
(drawn from `seed_simulator`) and `s`. Every trajectory consumes the same sequence of draws
(one per noise location / measurement / readout error, a fixed number per term sub-program,
whether or not any trajectory of the batch drew that term). So for one seed the results do not
depend on the batch size: `batched_shots_gpu_max_batch=1` (one trajectory at a time) gives
exactly the same memory as any other batch size (tested). The stream is not Aer's, so counts
match Aer statistically, not bit-for-bit (as for every path of aer-metal).

**When it is used.** Options `batched_shots_gpu` (default `True`; Aer's default is `False`,
but Aer's CPU path has shot branching and parallel shots, which this GPU path replaces),
`batched_shots_gpu_max_qubits` (default 16, as Aer), `batched_shots_gpu_max_batch` (default
automatic). The batched path runs when the part of the circuit after the deterministic prefix
contains quantum errors, every op in it can be batched (unitary gates, quantum errors on up
to 4 qubits, Kraus on up to 3, measure, reset, readout errors, barriers — no control flow, no
`save_*`, no `initialize` after the first measurement), the circuit has `n <= max_qubits`
and more than one shot. Otherwise the shot-branching interpreter of N1 runs (control flow,
saves, larger circuits). `result.metadata` reports `batched_shots`, `batch_size`,
`batch_rounds`.

## 5. Density matrix (milestone N3)

| Aer | aer-metal (`densitymatrix.py`) |
|---|---|
| `DensityMatrix` (`density_matrix/densitymatrix.hpp`): ρ stored as a `2n`-qubit vector, column-stacked (`ρ[r,c]` at `r + c·2^n`) | `MetalDensityMatrix` wraps a `2n`-qubit `MetalStateVector` with the same layout. It offers the statevector's gate / measurement interface on *logical* qubits, so the executor (measure sampling, shot branching, control flow, saves) runs on it unchanged |
| `apply_unitary_matrix`: one superoperator `conj(U) ⊗ U` on `q ∪ q+n` for gates on ≤ 4 qubits (`apply_unitary_threshold_`), else `U` on `q` and `conj(U)` on `q + n` | same, with the threshold at 2 qubits (on the GPU two k-qubit passes are cheaper than one 2k-qubit pass for k ≥ 3; the result is the same). Diagonal gates: one diagonal `conj(d) ⊗ d`; mcx / mcphase / swap / permutations: once on each half |
| `apply_superop_matrix(qubits, S)` on `qubits ∪ qubits+n` | same (`S` is a `2k`-qubit dense matrix; the dense kernels go up to 10 qubits, so superoperators on up to 5 qubits) |
| noise with the density matrix: every quantum error → one superoperator op (`Method::superop`, metadata `noise: "superop"`); `kraus` / `superop` instructions → superoperators | same (`Lowerer(density=True)`) |
| probabilities = diagonal | strided read of the diagonal (unified memory), marginalised on the host in double |
| measure: sample outcome, `P ρ P / p` (`measure_reset_update`); with several shots and mid-circuit measurements the state is branched per outcome | same (the shot-branching interpreter of N1, on density matrices) |
| reset = the reset superoperator (`Linalg::SMatrix::reset`), deterministic | same, one 1-qubit reset superoperator per qubit (identical channel; fusible) |
| readout error after sampling | same as the statevector path |
| saves: `save_density_matrix` (partial trace), `save_probabilities(_dict)`, `save_amplitudes_sq`, `save_expval(_var)` (Tr(Pρ)), `save_state` → key `density_matrix`, `single` remapped to `average`; `save_statevector(_dict)` / `save_amplitudes` are invalid | same |
| `initialize` is not a density-matrix instruction (Aer rejects it) | accepted when `method="density_matrix"` is forced (ρ → AρA† with A = \|v⟩⟨0\|); like Aer, it keeps the automatic choice on the statevector |
| fusion for density matrix: threshold 7, max fused qubits 2 (`state_controller` / `AerSimulator` defaults); `SuperOpFusion` when the circuit holds superop / kraus / reset ops: gates and noise in one window become one superoperator | same defaults (`fusion_threshold=None`, `fusion_max_qubit=None` resolve per method); `FusionConfig.superop` fuses unitaries and superoperators into one superoperator. Cache blocking is not used with the density matrix |
| `Controller::automatic_simulation_method`: density matrix when the noise model has quantum errors, `n < 30`, `shots > 2^n`, the method is valid (instructions + memory) and the circuit can be measure-sampled (`Circuit::set_params` `can_sample`, after truncating ops that feed no result) | `method="automatic"` (the default, as in Aer) makes the same choice; `method="statevector"` / `"density_matrix"` force it. Aer picks its stabilizer method for small-shot Clifford circuits; aer-metal uses the statevector there |

Limits: one GPU buffer holds a `2n`-qubit vector, so the density matrix goes up to
`n = 16` (2^32 amplitudes, 32 GiB) on a 128 GB machine.

## 6. Supported in 0.2.0a1

- `NoiseModel` with `add_all_qubit_quantum_error`, `add_quantum_error` (qubit-specific),
  `add_all_qubit_readout_error`, `add_readout_error`; errors on any gate name or label, on
  `measure` and on `reset`; composed errors.
- `QuantumError` built from any mixture of circuits of unitary gates, `pauli`, `reset` and
  `kraus` instructions; all of `qiskit_aer.noise`'s standard errors (`depolarizing_error`,
  `pauli_error`, `amplitude_damping_error`, `phase_damping_error`,
  `phase_amplitude_damping_error`, `thermal_relaxation_error`, `reset_error`,
  `coherent_unitary_error`, `mixed_unitary_error`, `kraus_error`); `PauliError`,
  `PauliLindbladError`.
- `ReadoutError` on one or several qubits.
- `QuantumError.to_instruction()` placed in a circuit; `kraus` / `superop` instructions in
  circuits (ideal model too).
- `NoiseModel.from_backend(...)` models (they are made of the errors above), including the
  relaxation-on-`delay` pass.
- Noise inside control flow (`if_test`, loops, `switch`) — errors are inserted when the body is
  lowered.

## 7. Not supported in 0.2.0a1 (raise `NotImplementedError`)

- Non-local quantum errors (error qubits different from the gate qubits). They were removed
  from Qiskit Aer's Python API; legacy objects that carry them are rejected.
- `measure` instructions inside error circuits (Aer rejects them too).
- Conditional instructions inside error circuits.
- Error circuits containing `initialize`, control flow or other non-gate instructions.
- Errors acting on more than 5 qubits with `method="density_matrix"` (superoperator on > 10
  qubits).
- `save_statevector`, `save_statevector_dict`, `save_amplitudes` with
  `method="density_matrix"` (as in Aer).
- `method` values other than `statevector`, `density_matrix`, `automatic`.

## 8. Precision

The GPU computes in float32 (complex64). Probabilities used for sampling (branch
multinomials, Kraus norms, measurement) are accumulated per thread in float with compensated
sums and finished on the host in double, as in v0.1. Tests compare against Aer double
precision: counts with a shot-noise bound (see `tests/test_noise.py`), density-matrix
probabilities with an absolute tolerance reported as a function of circuit depth.

Density matrix vs Aer `density_matrix` (double), 6 qubits, depolarizing noise on every
gate, layered random circuits (`tests/test_density_matrix.py::test_error_vs_depth`): max
absolute error of the probabilities 9.1e-9 at depth 10, 3.4e-8 at depth 50, 4.5e-8 at
depth 200 (measured 2026-11-28). The test suite uses 2e-5 per entry.
