# aer-metal 0.2.0a1 — technical report

aer-metal is a GPU statevector simulator for Apple Silicon. It ports the GPU statevector
path of Qiskit Aer (`qubitvector_thrust.hpp` and the Thrust kernels in `chunk/`) from
CUDA/Thrust to Metal, and exposes it as a Qiskit `BackendV2` (`MetalSimulator`).

This report covers what works, what does not, how precise it is, and how fast it is.
Sections 1–8 describe the noiseless simulator (0.1). Section 9 covers noise simulation, new in
0.2. Section 10 compares the statevector method with MettleQ.
All measurements were taken on one machine: an Apple M5 Max (18 CPU cores, 40-core GPU,
128 GB unified memory), macOS 26.4, arm64 CPython 3.12.13, qiskit 2.6.2, qiskit-aer 0.18.4.

## 1. Summary

- **Correct.** The test suite compares against Qiskit's `Statevector`, against
  `AerSimulator`, and against analytic answers. It covers random circuits on 1–16 qubits,
  QFT, Quantum Volume, Grover, GHZ, dynamic circuits, every save instruction, fusion,
  blocking, sampling, memory guards and a small HHL solver. Opt-in checks with known exact
  answers pass at 31, 32 and 33 qubits.
- **Fast at medium and large sizes.** It was compared with Aer on all CPU cores, starting
  from a cold CPU, in the same session. At 24–26 qubits aer-metal was 14–29x faster than
  Aer double precision, and at 14–22 qubits 1.2–9.6x faster. At 12 qubits it lost on
  Quantum Volume (0.9x) and on random circuits (0.6x).
- **Large.** One GPU buffer holds a 33-qubit complex64 state (64 GiB) on a 128 GB machine.
  QFT on 33 qubits runs in about 10 s.
- **Noise (0.2).** `MetalSimulator(noise_model=...)` accepts a `qiskit_aer.noise.NoiseModel`
  and runs Aer's noise algorithms on the GPU: trajectories (batched on the GPU), density
  matrix, and Aer's automatic choice between them. Counts match Aer within shot noise. On
  noisy circuits of 10–20 qubits with both simulators on the automatic method, aer-metal was
  1.2–94x faster than Aer double precision; up to 8 qubits neither wins (0.5–1.5x). See
  section 9.
- **Limited.** It uses float32 only and runs only on Apple Silicon.

## 2. What works

| area | status |
|---|---|
| Gates | All standard gates, `unitary` (up to 10 qubits from the matrix, larger ones through their definition), `diagonal`, `mcx`/`mcy`/`mcz`/`mcphase`/`mcu`/`mcswap` including `ctrl_state`, permutations. |
| State preparation | `initialize` and `state_preparation` load the vector directly. No gate synthesis is done. |
| Shots | `counts`, `memory=True`, `seed_simulator`, `parameter_binds`. If all measurements come at the end, the circuit is simulated once and then sampled. |
| Dynamic circuits | Mid-circuit `measure`, `reset`, `if_else`, `while_loop`, `for_loop`, `switch`, `box`, `Var`/`store`. These use shot branching as in Aer. If the branches would not fit in memory, shots run one at a time. |
| Save instructions | `save_statevector(_dict)`, `save_state`, `save_probabilities(_dict)`, `save_amplitudes(_squared)`, `save_expectation_value(_variance)`, `save_density_matrix`, including the `pershot` and `conditional` variants. |
| Fusion | A port of Aer's `NQubitFusion` and `CostBasedFusion`. It takes the same options as Aer. |
| Blocking | Threadgroup-memory blocking, explained in section 5. On by default. |
| Primitives | `BackendSamplerV2` and `BackendEstimatorV2` work with `MetalSimulator()`. |
| Large states | Up to `device.maxBufferLength` (80.6 GiB on the test machine, enough for 33 qubits). Every allocation or host copy is checked first and raises `MemoryError` if it would not fit. The final state can be read without a copy. |
| Packaging | An sdist and a cp312-abi3 wheel. For 0.2.0a1 the sdist was installed into a fresh Python 3.11 virtualenv and the wheel into fresh 3.12 and 3.13 virtualenvs; the full test suite (381 passed, 5 skipped) and the README examples, including the noise example, passed in each. |

Test suite (0.2): 381 passed and 5 skipped (the skips are opt-in tests of 31 qubits and
up). It takes about 2.5 minutes; the 0.1 part alone (241 tests) about 25 s.

## 3. What does not work (yet)

- **Some noise features** (non-local errors and others listed in section 9) raise
  `NotImplementedError`.
- **Double precision.** `precision="double"` is rejected (see section 4).
- **Other methods.** Only `automatic`, `statevector` and `density_matrix` are available.
- **Legacy `c_if`.** Use `if_test` instead.
- **Aer's `DiagonalFusion` pass** has not been ported. Windows of diagonal gates are
  still fused into one diagonal operation.
- **Lowering runs in Python.** It costs about 8 µs per operation. That is noticeable on
  circuits with thousands of gates at 16–20 qubits (section 6).
- **Dense gates on more than 10 qubits** go through their definition. Aer's LU path for
  them has not been ported.
- **5-qubit fused matrices** are compute-bound on the GPU (about 355 GB/s, against about
  530 GB/s for 1–4 qubits). They are therefore kept out of blocks.
- **Saves of type `single` under shot branching** hold the value of the last branch
  processed, not necessarily the last shot.
- **Freed large states.** A large freed buffer is returned to the OS lazily, over a few
  seconds. Two 33-qubit runs back to back in one process can briefly need twice the
  memory, so the large-state tools run one process per state. The cause has not been
  established.

## 4. Precision

Apple GPUs have no FP64. The state is stored as complex64. All GPU arithmetic is float32,
except that reductions (norms, probabilities, sampling) accumulate in float with
compensated sums and finish in double on the host.

Measured against Aer in double precision:

| measure | value |
|---|---|
| fidelity, every benchmark row with n ≤ 24 (QFT, QV, random; 39 rows) | 0.9999944 – 1.0000004 |
| largest amplitude error, random circuits 1–16 q | < 1e-5 (the test threshold); typically about 1e-7 |
| relative amplitude error, QFT at 31 / 32 / 33 q against the analytic answer | 1.3e-6 / 1.2e-6 / 1.3e-6 |
| HHL 4×4: post-selected solution against A⁻¹b (exact QPE) | 1.4e-7 |
| counts | agree with Aer within shot noise (total-variation-distance tests with a shot-noise bound) |

In the first benchmark run, Aer in single precision gave the same fidelities to about
1e-7, so the error comes from float32 itself and not from the port. Fidelities slightly above 1 come from float32 drift
in the norm. The largest drift is on deep circuits that are not fused (about 1000 gates
on QV at 10–14 q).

If your results depend on amplitudes being accurate below about 1e-6, use Aer on the CPU.
A double-float emulation path would close this gap but has not been built.

## 5. How it is built

- **One buffer.** The state is a single `MTLBuffer` in shared storage. On unified memory
  the CPU and GPU see the same pages, so nothing is copied between host and device. The
  largest buffer the device allows (80.6 GiB) is bigger than a 33-qubit state, so Aer's
  chunking scheme was not needed and was not ported. 34 qubits (128 GiB) does not fit in
  RAM.
- **Kernels.** The Metal kernels mirror Aer's Thrust functors and their index math:
  dense matrices on 1–5 qubits (unrolled), a cached-matrix kernel for up to 10 qubits,
  diagonals, multi-controlled gates, swap and permutation, initialize, norm and
  probability reductions, Pauli expectation values, measurement collapse, and chunk sums
  for sampling. They are compiled at runtime from source embedded in the module, so the
  offline Metal compiler is not required.
- **Batching.** Gates are encoded into one command buffer, up to 256 dispatches each, and
  the CPU waits only when it has to read a result. There is no round trip per gate.
- **Threadgroup blocking.** Most kernels are limited by memory bandwidth: every gate reads
  and writes the whole state. A blit copy reaches about 505 GB/s and the 1–4-qubit matrix
  kernels about 530 GB/s, so a single pass costs about 2 ms at 26 qubits. Blocking
  collects consecutive gates whose target qubits lie in a set of 12 "local" qubits. One
  threadgroup then loads 2^12 amplitudes into on-chip memory, applies all of those gates,
  and writes the result back once. Controls and diagonal bits may be on any qubit.
  Consecutive unit-modulus diagonal gates (cp, cz, rz, s, t, small diagonals) are merged
  into a single "phase sum" record, which costs one `sincos` per amplitude. A QFT on 26
  qubits then needs 5 passes instead of 134.
- **Fusion before blocking.** Fusion up to 2 qubits gave the fastest blocks. With
  blocking off, fusion goes up to 5 qubits as in Aer.
- **Sampling.** With 20 or fewer measured qubits, shots are drawn from marginal
  probabilities computed on the GPU. With more, GPU chunk sums over 4096 amplitudes are
  computed first, and the host scans only the chunks that receive samples, in double.

GPU time at 26 qubits, unblocked (fusion up to 5) against blocked (fusion up to 2,
blocking 12, phase sums), from the same run (`tools/bench_blocking.py`):

| circuit | passes unblocked → blocked | GPU ms unblocked | GPU ms blocked | gain |
|---|---|---|---|---|
| QFT | 134 → 5 | 265 | 42 | 6.3x |
| Quantum Volume (depth 26) | 200 → 29 | 401 | 144 | 2.8x |
| random, depth 20 | 115 → 20 | 231 | 93 | 2.5x |

## 6. Performance

### Method

The circuits use fixed seeds and are transpiled once to `u`, `cx`, `cp`
(optimization_level 0). Every backend gets the same input:

- `qft`: H on all qubits, then `QFTGate(n)`,
- `qv`: `quantum_volume(n, depth=n)`,
- `random`: `random_circuit(n, depth=20, max_operands=2)`.

The timed quantity is the wall time of `backend.run(qc + save_probabilities([0]),
shots=1).result()`. For aer-metal this includes Python lowering, fusion and blocking.
Aer ran `AerSimulator(method="statevector")` with its default fusion, on all cores. The
scripts are in `bench/` (`bench_v1.py` streams rows and can resume).

### The thermal-throttling finding

Under sustained load, Aer on the CPU slows down within about a second and recovers after
an idle period. A 24-qubit QFT on Aer double, repeated after 90 s of idle, took 0.93,
1.86, 2.80, 2.62, 3.10 … 4.7 s. Fresh processes run back to back each took about 2.4 s.
`pmset -g therm` reported no thermal warning. This is system-level CPU power or thermal
management; which of the two was not established. The GPU does not slow down this way:
a 26-qubit QFT took 0.30 s on each of 10 repeats.

Aer's threading also stops helping at about 6 threads. A 26-qubit QFT took 28.5 s on 1
thread, 12.9 s on 6 and 13.9 s on 18.

So every Aer number below is **cold**: the machine sits idle for 45 s before each single
Aer run. That is the best case for Aer and the fair comparison for short jobs. Long jobs
on a hot CPU will see larger speedups than these. An early sweep that ran back to back
for 45 minutes measured that sustained regime, but its Aer numbers are not used here
(see *Aer was re-measured on purpose* below).

Power also matters. One aer-metal benchmark attempt on battery (macOS power mode 1) ran
2–4x slower end to end, and short blocked GPU runs were up to 13x slower. Yet the kernel
bandwidth measured in the same minute was normal. The cause was not established. Aer was
not measured on battery. Every number in this report was measured on AC power (power
mode 2), with the GPU otherwise idle.

### Results

All rows were measured in one session on AC power: aer-metal first (GPU otherwise
idle), then Aer on a cold CPU (45 s idle before each single run). The table is
`bench/headline.py`; every n and the lowering/GPU split are in `bench/RESULTS_m5.md`.

| circuit | qubits | aer-metal | Aer double | Aer single | speedup vs double |
|---|---|---|---|---|---|
| QFT | 12 | 1.6 ms | 2.5 ms | 2.7 ms | 1.6x |
| QFT | 14 | 2.3 ms | 3.7 ms | 4.0 ms | 1.6x |
| QFT | 16 | 3.6 ms | 9.8 ms | 6.2 ms | 2.7x |
| QFT | 18 | 4.8 ms | 14.8 ms | 11.4 ms | 3.1x |
| QFT | 20 | 8.1 ms | 29.5 ms | 33.3 ms | 3.6x |
| QFT | 22 | 10.4 ms | 99.0 ms | 89.6 ms | 9.6x |
| QFT | 24 | 21.4 ms | 0.43 s | 0.40 s | 20x |
| QFT | 26 | 74.6 ms | 2.12 s | 2.02 s | 28x |
| Quantum Volume | 12 | 12.3 ms | 10.7 ms | 12.8 ms | 0.9x |
| Quantum Volume | 14 | 10.6 ms | 25.3 ms | 27.5 ms | 2.4x |
| Quantum Volume | 16 | 14.8 ms | 17.7 ms | 18.2 ms | 1.2x |
| Quantum Volume | 18 | 20.2 ms | 30.2 ms | 33.7 ms | 1.5x |
| Quantum Volume | 20 | 22.5 ms | 75.0 ms | 62.9 ms | 3.3x |
| Quantum Volume | 22 | 32.3 ms | 0.24 s | 0.29 s | 7.4x |
| Quantum Volume | 24 | 68.4 ms | 1.27 s | 0.97 s | 19x |
| Quantum Volume | 26 | 0.21 s | 6.09 s | 5.85 s | 29x |
| random, depth 20 | 12 | 9.1 ms | 5.4 ms | 5.6 ms | 0.6x |
| random, depth 20 | 14 | 8.5 ms | 11.5 ms | 12.1 ms | 1.3x |
| random, depth 20 | 16 | 7.8 ms | 12.8 ms | 10.8 ms | 1.6x |
| random, depth 20 | 18 | 9.3 ms | 21.8 ms | 15.0 ms | 2.4x |
| random, depth 20 | 20 | 17.2 ms | 55.6 ms | 55.0 ms | 3.2x |
| random, depth 20 | 22 | 12.9 ms | 70.0 ms | 63.0 ms | 5.4x |
| random, depth 20 | 24 | 43.4 ms | 0.62 s | 0.62 s | 14x |
| random, depth 20 | 26 | 0.13 s | 3.08 s | 2.92 s | 23x |

![wall time vs qubits](bench_wall.png)

- **Crossover.** aer-metal is faster at every measured n ≥ 14 in all three families,
  and for QFT also at 12. At 12 qubits Aer wins on QV and random circuits. There,
  aer-metal's GPU time plus Python lowering (9–12 ms) is longer than Aer's whole run
  (5–11 ms). When the same 12-qubit circuits were run warm and back to back, aer-metal
  took 4–6 ms. So at this size the result depends on what the GPU was doing just
  before; the cause was not established, and Aer was not measured warm.
- **Where the time goes.** At 16–22 qubits the GPU work takes 1–9 ms. Python lowering
  and fusion take another 2–23 ms, most of it on QV, which has thousands of 2-qubit
  gates. Above 24 qubits the GPU work dominates, and the run is bound by memory
  bandwidth.
- **Beyond 26 qubits** only aer-metal was measured: QFT 0.27 s / 1.08 s, QV 0.80 s /
  3.47 s and random 0.46 s / 1.58 s at 28 / 30 qubits. In an earlier sustained-load
  sweep, Aer double took 297 s (QFT), 754 s (QV) and 296 s (random) at 30 qubits. That
  sweep came from the session whose Aer numbers turned out to be slow (next point), so
  those figures are not used for any speedup.
- **Aer was re-measured on purpose.** An earlier cold-CPU Aer run on the same machine was
  2.6–3.3x slower than the run reported here (QFT at 26 qubits: 5.9 s then, 2.1 s now).
  That run did not record the power state, and the cause is not known. Comparing against
  it would have overstated aer-metal's speedup by the same factor, so only Aer numbers
  measured alongside aer-metal are used here. GPU-only time for the unblocked 26-qubit
  QFT was about the same in both sessions (0.29 s and 0.26 s), so the GPU side did not
  change.
- **Aer single vs double.** Aer's single-precision mode gained little over double.
  The ratio of double to single time was 0.8–1.6 overall, and 0.8–1.3 at 20 qubits
  and above.

### Large states (31–33 qubits, aer-metal only)

| circuit | 31 q | 32 q | 33 q |
|---|---|---|---|
| QFT | 2.2 s | 4.5 s | 10.2 s |
| Quantum Volume | 7.2 s | 16.5 s | 35.3 s |
| random, depth 20 | 3.8 s | 7.1 s | 7.4 s |

These are single runs, one process each, and include the first touch of the state
buffer. The time roughly doubles with each added qubit, because the passes are
bandwidth-bound. The random circuit differs at each n and is smaller at 33 q, so that
row is not a scaling series. Python lowering takes under 0.06 s. Peak memory is the
state plus about 0.2 GiB. Without blocking, the same circuits took 2.0–5.7x longer
(QFT at 33 q: 53 s). Those older rows did not record GPU utilisation, and another
application may have been using the GPU at the time, so that ratio is uncertain.

With blocking on, the 33-qubit checks against analytic answers pass: GHZ with 2000
shots in 4.7 s, QFT in 8.6 s with a relative amplitude error of 1.1e-6, a product state,
and a dynamic circuit (mid-circuit measurement, reset and `if_test`, 4 shots, 65 s; the
prefix is re-simulated for each shot because no second 64 GiB state fits).

Aer double was not run at 31 qubits or above. Raw data is in `bench/RESULTS_m5_large.md`
(with blocking) and `bench/RESULTS_m4_large.md` (without).

## 7. Reproducing

```bash
./tools/build.sh                                        # editable build into .venv
.venv/bin/python -m pytest -q tests                     # 381 tests, ~2.5 min
AER_METAL_BIG=1 .venv/bin/python -m pytest -q tests/test_big.py   # 31 q, needs ~40 GB free
./tools/run_big.sh 33                                   # analytic checks at 33 q
.venv/bin/python bench/bench_v1.py --help               # benchmarks (check AC + idle GPU)
.venv/bin/python bench/bench_n5.py --help               # noise benchmarks (section 9)
```

## 8. Release

Packaging is done and was tested in fresh virtualenvs. Uploading to PyPI is a manual
step. The exact commands are in [docs/RELEASE.md](RELEASE.md).

## 9. Noise simulation (0.2)

### What works

`MetalSimulator(noise_model=nm)` takes a `qiskit_aer.noise.NoiseModel` unchanged. The noise
algorithms are ported from Aer (`src/noise/`, the statevector and density-matrix states,
the batched-shots executor and shot branching); [NOISE_DESIGN.md](NOISE_DESIGN.md) maps
each Aer component to its counterpart here and lists every supported and unsupported
feature.

| area | status |
|---|---|
| Noise model | All-qubit and qubit-specific quantum errors on any gate name or label, on `measure` and `reset`; readout errors on one or several qubits; `NoiseModel.from_backend(...)` including relaxation on `delay`. Errors are inserted where Aer inserts them. |
| Errors | Unitary mixtures (sampled as gates), Pauli, reset and Kraus terms; every standard error in `qiskit_aer.noise`, `PauliError`, `PauliLindbladError`; `QuantumError`, `kraus` and `superop` instructions in circuits. |
| `method="statevector"` | Trajectories. Kraus errors use Aer's norm-based sampling, with the probabilities taken from a GPU reduced density matrix of the error's qubits. Shot branching splits the shots between sampled outcomes. Up to 16 qubits (by default), trajectories are batched: many in one GPU buffer, one dispatch per operation for all of them, including mid-circuit measurement, reset, `initialize` and `state_preparation`. |
| `method="density_matrix"` | The density matrix as a 2n-qubit vector on the GPU; gates as superoperators (≤ 2 qubits) or as U and conj(U); noise as superoperators; superoperator fusion. Up to 16 qubits on a 128 GB machine. |
| `method="automatic"` | The default, as in Aer, with Aer's rule: the density matrix when the circuit has quantum errors, fewer than 30 qubits, more shots than 2^n and nothing a density matrix cannot run; otherwise the statevector. |

Not supported (raise `NotImplementedError`): non-local quantum errors, errors on more than
5 qubits with the density matrix, measurements, conditionals or non-gate instructions
inside error circuits, `save_statevector`/`save_amplitudes` with the density matrix (as in
Aer).

### How it was validated

- **Counts against Aer** (`tests/test_noise.py`, `tests/test_batched.py`): every standard
  error type, readout errors, qubit-specific overrides, measure and reset errors, labels,
  error instructions, mid-circuit measurement with `if_test`, and `NoiseModel.from_backend`.
  Each test compares the counts with a 200k–400k-shot Aer reference (or with the exact
  distribution from Aer's density matrix): every outcome must lie within 5 standard
  deviations (+1/N), and the total variation distance within the sum of the per-outcome
  bounds. Seeds are fixed. The result metadata (which noise method ran) must equal Aer's.
- **Batched against unbatched**: batch size 1, 64 and automatic give identical counts for the
  same seed.
- **Density matrix against Aer `density_matrix`** (`tests/test_density_matrix.py`):
  probabilities, reduced density matrices and expectation values for three noise models on
  2, 4 and 9 qubits, with fusion on and off; counts against the exact distribution; the
  automatic method choice equals Aer's in 10 cases.

Full suite: 381 passed, 5 skipped (the skips are opt-in tests of 31 qubits and up).

### Precision

Probabilities used for sampling (branch multinomials, Kraus norms, measurement) are summed
per thread in float with compensated sums and finished in double on the host. One
exception: in batched trajectories, the outcome of a reset (including the reset terms of
relaxation errors) is drawn on the GPU from float32 sums, without the double finish. Density
matrix against Aer double precision, 6 qubits, depolarizing noise on every gate: the
largest absolute error in the probabilities is 9.1e-9 at depth 10, 3.4e-8 at depth 50 and
4.5e-8 at depth 200. Counts are not bit-identical to Aer's for the same seed, because the
random numbers are drawn in a different order.

### Performance

**Method.** `bench/bench_n5.py`, same protocol as section 6: AC power, GPU idle before each
aer-metal cell (the reading is recorded per row), 45 s of idle (or as long as the previous
Aer run, if shorter) before each Aer cell, so Aer starts on a cool CPU. Three circuit
families, transpiled once to rz/sx/x/cx + measure so every backend runs the same circuit:
`layered` (rx/rz layers and a cx brick, depth 5), `qv` (`quantum_volume(n, depth=5)`) and
`qft`. Two noise models: *light* = depolarizing 1e-3 (1q) / 1e-2 (2q) and 2 % readout
error; *heavy* = thermal relaxation (T1 50 us, T2 30 us; 1 us 1q and 6 us 2q gates) and
2 % readout error. 1000 and 10000 shots, 6–24 qubits; a series stops once its next cell is
predicted to take over 120 s. The timed quantity is the wall time of `run(...).result()`.
The comparison below applies Aer's automatic rule to both simulators (density matrix when
shots > 2^n, else trajectories) and compares with Aer in double precision; every backend
and precision is in `bench/RESULTS_n5.md`. Tables: `bench/headline_n5.py`.

Speed-up of aer-metal over Aer, both on the automatic method (Aer time / aer-metal time; > 1 = aer-metal faster), lowest to highest over the three circuit families. Empty: not measured, because one of the runs was predicted to take over 120 s.

| qubits | light, 1000 shots | light, 10000 shots | heavy, 1000 shots | heavy, 10000 shots |
|---|---|---|---|---|
| 6 | 0.7-1.5x | 0.8-1.4x | 0.6-1.4x | 0.9-1.5x |
| 8 | 0.5-0.8x | 1.0-1.4x | 0.7-1.0x | 1.0-1.1x |
| 10 | 2.3-3.5x | 2.7-6.4x | 2.1-2.6x | 2.9-5.9x |
| 12 | 2.6-3.2x | 27.3-84.9x | 1.7-2.3x | 30.2-94.2x |
| 14 | 4.0-6.1x | 6.2-7.5x | 2.6-3.5x | 4.3-5.3x |
| 16 | 1.2-4.0x | 2.2-9.7x | 2.6-4.4x | 4.5x |
| 18 | 2.4-7.9x |  | 1.6-4.1x |  |
| 20 | 5.7-10.5x |  |  |  |

Quantum Volume (depth 5), wall time of `run(...).result()`:

| qubits | noise | shots | method chosen | aer-metal | Aer double | speed-up |
|---|---|---|---|---|---|---|
| 8 | light | 1000 | density matrix | 13 ms | 7 ms | 0.5x |
| 12 | light | 1000 | trajectories | 70 ms | 221 ms | 3.2x |
| 16 | light | 1000 | trajectories | 1.9 s | 2.1 s | 1.2x |
| 8 | light | 10000 | density matrix | 13 ms | 14 ms | 1.0x |
| 12 | light | 10000 | density matrix | 41 ms | 1.1 s | 27.3x |
| 16 | light | 10000 | trajectories | 18.4 s | 40.4 s | 2.2x |
| 8 | heavy | 1000 | density matrix | 11 ms | 9 ms | 0.8x |
| 12 | heavy | 1000 | trajectories | 131 ms | 287 ms | 2.2x |
| 16 | heavy | 1000 | trajectories | 3.6 s | 9.3 s | 2.6x |
| 8 | heavy | 10000 | density matrix | 12 ms | 13 ms | 1.1x |
| 12 | heavy | 10000 | density matrix | 39 ms | 1.2 s | 30.2x |

- **Up to 8 qubits** both take milliseconds and neither wins consistently (0.5–1.5x).
  aer-metal's fixed per-run costs (Python lowering, GPU dispatch) are as large as the
  simulation itself.
- **From 10 qubits** aer-metal was faster in every cell measured. The biggest factors come
  from the density matrix at 12 qubits and 10000 shots (40–60 ms on the GPU against
  1.1–5.8 s for Aer's density matrix). Trajectories are 1.2–10.5x faster.
- **The GPU density matrix is often the faster choice even when Aer's rule picks
  trajectories** (shots ≤ 2^n), by up to 20x at 14 qubits. `method="automatic"` keeps Aer's
  rule so that a circuit gets the same method as on Aer. At 10–14 qubits,
  `method="density_matrix"` is the faster explicit choice.
- **Resets on the GPU.** Heavy noise is thermal relaxation with T2 < T1. Aer writes it as a
  mixture with reset terms, so nearly every gate can reset a qubit. The first benchmark run
  drew each batched reset outcome on the host, and there aer-metal lost to Aer at 10–14
  qubits with 1000 shots (0.1–0.9x). Drawing the outcome on the GPU made those runs
  1.8–37x faster (1.7–3.5x faster than Aer). The before/after table is in
  `bench/RESULTS_n5.md`.
- **Above 16 qubits** trajectories are not batched; they use shot branching, or one
  trajectory at a time when the branches do not fit in memory.
- Long single runs vary: the same code path at 18 qubits took 44 s and 56 s in two
  back-to-back runs. The cause was not investigated.


## 10. Comparison with MettleQ

[MettleQ](https://github.com/MonitSharma/MettleQ) is another Apple Silicon simulator for
Qiskit (and PennyLane). Its statevector method runs on the GPU through MLX and custom Metal
kernels. It also has a bounded matrix-product-state method, a PennyLane device and an
adaptive CPU/GPU backend, none of which aer-metal has. Like aer-metal, it describes itself
as alpha software. This section compares only the statevector method. Noise was not compared.

### Method

- Versions: aer-metal 0.2.0a1 (from PyPI) and MettleQ 0.3.1 (commit `6d55735`), with
  qiskit 2.6.2, qiskit-aer 0.18.4 and mlx 0.32.5, on the machine described at the top of
  this report.
- The circuits are the ones from section 6: QFT, Quantum Volume of depth n, and random
  circuits of depth 20, transpiled to `u, cx, cp` at optimization level 0.
- Both simulators ran `backend.run(qc, shots=1).result()` on the circuit with
  `measure_all()`, in complex64 on the GPU. MettleQ used
  `MettleQBackend(method="statevector", device="gpu")`; aer-metal used `MetalSimulator()`.
- Each simulator was warmed up first. The order alternated between circuits. Each
  measurement waited for an idle GPU (≤ 10 % utilisation, three readings in a row) and
  required AC power. Every row recorded 0 % GPU utilisation.
- The time is the median of up to 5 repetitions, or of as many as fit in about 2 s.
- Everything ran in one session, 2026-11-29 01:51–02:00.
- Fidelity is |⟨ref|ψ⟩|² against Aer in double precision, without renormalising ψ.
- Script: `bench/compare_mettleq.py`. Raw data: `bench/results_mettleq_compare.csv`.

### Results (wall time; ratio = MettleQ / aer-metal)

| qubits | QFT aer-metal | QFT MettleQ | ratio | QV aer-metal | QV MettleQ | ratio | random aer-metal | random MettleQ | ratio |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 1.6 ms | 8.0 ms | 5.0x | 8.2 ms | 75.4 ms | 9.2x | 4.2 ms | 48.7 ms | 11.5x |
| 12 | 2.7 ms | 9.6 ms | 3.6x | 14.7 ms | 108.4 ms | 7.4x | 9.0 ms | 74.7 ms | 8.3x |
| 14 | 3.6 ms | 11.1 ms | 3.1x | 13.7 ms | 146.7 ms | 10.7x | 9.4 ms | 81.0 ms | 8.7x |
| 16 | 5.6 ms | 12.4 ms | 2.2x | 19.2 ms | 192.6 ms | 10.1x | 9.9 ms | 89.2 ms | 9.0x |
| 18 | 7.5 ms | 15.6 ms | 2.1x | 28.6 ms | 243.2 ms | 8.5x | 13.2 ms | 109.3 ms | 8.2x |
| 20 | 16.5 ms | 14.7 ms | 0.9x | 36.3 ms | 306.8 ms | 8.5x | 25.4 ms | 137.0 ms | 5.4x |
| 22 | 11.0 ms | 25.1 ms | 2.3x | 39.0 ms | 434.8 ms | 11.2x | 12.7 ms | 128.7 ms | 10.1x |
| 24 | 21.3 ms | 75.8 ms | 3.6x | 72.6 ms | 767.6 ms | 10.6x | 43.9 ms | 372.5 ms | 8.5x |
| 26 | 72.7 ms | 290.8 ms | 4.0x | 212.3 ms | 2.23 s | 10.5x | 128.9 ms | 1.15 s | 8.9x |
| 28 | 265.7 ms | 1.44 s | 5.4x | 794.2 ms | 7.78 s | 9.8x | 458.0 ms | 3.75 s | 8.2x |
| 30 | 1.06 s | not run | – | 3.49 s | not run | – | 1.57 s | not run | – |

- **Speed.** aer-metal was faster in 29 of the 30 cells where both ran: 2.1–5.4x on QFT, 7.4–11.2x on
  Quantum Volume and 5.4–11.5x on random circuits. In the remaining cell, QFT at 20 qubits,
  MettleQ was faster (0.9x).
- **Accuracy.** Both are single precision. At 24 qubits the fidelity was
  1 − 3.6e-7 (QFT), 1 − 6.5e-5 (QV) and 1 − 3.2e-5 (random) for MettleQ, and within 2.4e-7
  (QFT), 2.1e-7 (QV) and 1.6e-6 (random) of 1 for aer-metal. For MettleQ the loss equals
  the drop in the state's norm. Both are well below shot noise for sampled counts.
- **30 qubits.** MettleQ was not included in the 30-qubit sweep. In two separate single runs of
  the 30-qubit QFT it took 611 s and 718 s, against 1.06 s for aer-metal. MLX reported a peak
  allocation of 100 GiB for the 8 GiB state (`mx.get_peak_memory()`). On this 128 GB machine
  that caused heavy swapping, which probably accounts for most of the time. The cause was not
  investigated further. At 31–33 qubits, aer-metal's peak memory is the state plus about 0.2 GiB
  (section 6).
- An earlier MettleQ run, in a different session, was 2–3.6x slower at 26–28 qubits than
  the numbers above. Only the same-session numbers are reported here.
- MettleQ's design aims at different goals: execution reports, memory preflight, and
  approximate methods for larger circuits. These numbers measure only exact statevector
  speed on one machine.
