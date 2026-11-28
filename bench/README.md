# Benchmarks v1 (M3) — aer-metal vs Qiskit Aer CPU

> **Superseded.** These are the first (M3) numbers, measured before threadgroup blocking.
> A later re-check found this run's Aer timings 2.6–3.3x slower than Aer on the same
> machine in a later session (cause not established), so the speedups below are
> overstated. The current numbers measure aer-metal and Aer in the same session:
> `RESULTS_m5.md` and `../docs/REPORT.md`.

Machine: Apple M5 Max (18 CPU cores, 40-core GPU, 128 GB unified memory), macOS 26.4,
arm64 Python 3.12.13, qiskit-aer 0.18.4 (arm64 wheel, OpenMP on). Details:
`results_v1_meta.json`.

## Method

- Circuits (fixed seeds), transpiled once to `u, cx, cp` (optimization_level 0), identical
  input for every backend:
  - `qft`: H on all qubits, then `QFTGate(n)`.
  - `qv`: `quantum_volume(n, depth=n)`.
  - `random`: `random_circuit(n, depth=20, max_operands=2)`.
- Every backend runs on default settings: fusion on, threshold 14, max 5 fused qubits.
  Aer runs `method="statevector"` at `precision="double"` and at `"single"`, using all cores
  by default.
- Timed quantity: wall time of `backend.run(qc + save_probabilities([0]), shots=1).result()`.
  For metal this includes the Python lowering + fusion (`lower_s`). `sim_s` is the backend's
  own `time_taken`. For metal it covers GPU execution only. For Aer it also covers Aer's C++
  fusion.
- Fidelity: `|<psi|psi_aer_double>|^2` from a separate untimed `save_statevector` run
  (n <= 24).
- Scripts: `bench_v1.py` (streaming, resumable), `run_v1.sh`, `run_v1_cold.sh`,
  `summarize_v1.py`, `aer_threads.py`.

## Two measurement regimes (important)

The CPU slows down within about 1 s of sustained load and recovers after sitting idle. The
logs are in `aer_threads.log.txt`. QFT-24 on Aer double, repeated after 90 s of idle, took
0.93, 1.86, 2.80, 2.62, 3.10 ... 4.7 s. Fresh processes run back to back each took about
2.4 s. `pmset -g therm` recorded no warning. The cause is system-level CPU power or thermal
management; which of the two has not been verified. The GPU does not slow down this way:
QFT-26 on metal took 0.30 s on each of 10 repeats.
Aer's threading also stops helping at about 6 threads. QFT-26 took 28.5 s on 1 thread,
12.9 s on 6 and 13.9 s on 18.

- **Sustained** (`RESULTS_v1.md`, 10–30 q): the whole sweep ran back to back for about
  45 min, with up to 5 reps per row. These are realistic numbers for long jobs. They
  overstate the speedup for short Aer runs. Metal's Python lowering also gets slower when
  the CPU is hot.
- **Cold** (`RESULTS_v1_cold.md`, 12–26 q): 45 s of idle before each single Aer run. This
  is the best case for Aer.

## Headline numbers (metal wall vs Aer double wall)

| circuit | n | metal | Aer double | speedup | regime |
|---|---|---|---|---|---|
| QFT | 24 | 0.079 s | 0.58 s | 7.4x | cold |
| QFT | 26 | 0.31 s | 5.9 s | 19x | cold |
| QFT | 30 | 8.9 s | 297 s | 33x | sustained |
| QV  | 24 | 0.20 s | 3.3 s | 17x | cold |
| QV  | 26 | 0.55 s | 16.8 s | 30x | cold |
| QV  | 30 | 8.7 s | 754 s | 87x | sustained |
| random | 24 | 0.11 s | 1.3 s | 12x | cold |
| random | 26 | 0.29 s | 10.1 s | 35x | cold |
| random | 30 | 3.9 s | 296 s | 76x | sustained |

At large n, Aer single precision is no faster than Aer double: it was within ±20 % at every
large n.

## GPU/CPU crossover (cold regime, end-to-end wall time)

- **QFT**: metal is faster at every measured n (12–26). Cold speedup is 2.4–3.6x at 12–19 q.
- **QV**: metal wins at 12–14 q (2.8–4.1x). It loses at 16 q (0.6x), ties at 17–18 q, and
  wins at every n >= 19. At 18 q, metal is slower than Aer single but faster than Aer double.
- **random**: metal wins at 12–14 q, loses at 16 q (0.9x), and wins at every n >= 17.

The dip at 15–18 q is not GPU time. Fusion switches on above 14 qubits, and the Python
lowering + fusion then costs 20–70 ms (QV-16: 71 ms lowering vs 2.5 ms on the GPU). **GPU
execution alone (`sim_s`) beats Aer's `time_taken` at every n >= 16 in both regimes**
(checked from the CSVs). It is behind at 12 q in some families, and at 14 q on QFT against
Aer single. There, ~500–800 unfused gates cost about 9 µs each in dispatch, while Aer works
from cache. A second M5 target is batching small gates or lowering the fusion threshold for
the GPU. The
first M5 target is moving fusion and lowering into C++, or caching it. That should push the
crossover below 12 q for all three families.

## Precision

Metal uses complex64. Fidelity against Aer double ranged from 0.9999951 to 1.0000003 over
all rows with n <= 24. QV at 10–14 q, which runs ~1000 unfused gates, showed the largest
drift. Aer single precision gave the same fidelities to about 1e-7. A value just above 1
comes from float32 norm drift.
