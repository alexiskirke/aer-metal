# N2 development timings: batched trajectories vs shot branching

Not a benchmark under the full M5 protocol (that is N5): one run per row, M5 Max on AC power,
seed 1, warm Metal pipelines (warm-up on the same circuit). Before every timed run the
script waits for an idle GPU (`Device Utilization %` <= 5 three readings in a row) and records
the highest reading of the row (`gpu %`); all rows below are 0. Measured 2026-11-28
09:52-10:15 (`logs/n2_timing_v4.csv`; the 3 q rows from the re-run in
`logs/n2_timing_v4_n3.csv` because one row of the first pass saw 18 %).
Script: `bench/n2_batched_vs_branching.py`; data: `bench/results_n2_batched.csv`.
(An earlier sweep taken while the GPU was busy with another workload was discarded.)

Circuits: layered random (rx, rz on every qubit, cx brick), depth 5, measure all.
Noise: `light` = depolarizing 1e-3 (1q) / 1e-2 (2q); `heavy` = thermal relaxation
(T1 = 50 us, T2 = 30 us, 1 us 1q / 6 us 2q gates); both with 2 % readout error.

- batched: aer-metal batched GPU trajectories (default for noisy circuits up to 16 qubits).
- branching: aer-metal shot branching (`batched_shots_gpu=False`); mode `fallback` = more than
  4096 branches, so the per-shot path ran.
- Aer: `AerSimulator(noise_model=nm)` with its default method, which Aer resolves to
  density_matrix here (shots > 2^n), i.e. not a trajectory simulator. The density-matrix
  comparison belongs to N3 / N5.

| n | noise | shots | batched s | branching s | branching mode | branching / batched | Aer (automatic) s | gpu % |
|---|---|---|---|---|---|---|---|---|
| 3 | light | 1000 | 0.007 | 0.053 | True | 7.6x | 0.003 | 0 |
| 3 | light | 10000 | 0.013 | 0.126 | True | 9.7x | 0.006 | 0 |
| 3 | heavy | 1000 | 0.039 | 0.741 | True | 19.0x | 0.002 | 0 |
| 3 | heavy | 10000 | 0.092 | 9.824 | fallback | 106.8x | 0.005 | 0 |
| 6 | light | 1000 | 0.008 | 0.142 | True | 17.7x | 0.006 | 0 |
| 6 | light | 10000 | 0.031 | 0.508 | True | 16.4x | 0.011 | 0 |
| 6 | heavy | 1000 | 0.087 | 2.534 | True | 29.1x | 0.006 | 0 |
| 6 | heavy | 10000 | 0.337 | 20.564 | fallback | 61.0x | 0.010 | 0 |
| 10 | light | 1000 | 0.029 | 0.356 | True | 12.3x | 0.042 | 0 |
| 10 | light | 10000 | 0.179 | 2.034 | True | 11.4x | 0.119 | 0 |
| 10 | heavy | 1000 | 0.485 | 3.822 | True | 7.9x | 0.048 | 0 |
| 10 | heavy | 10000 | 1.224 | 34.066 | fallback | 27.8x | 0.206 | 0 |
| 12 | light | 1000 | 0.031 | 0.466 | True | 15.0x | 0.098 | 0 |
| 12 | light | 10000 | 0.533 | 2.693 | True | 5.1x | 7.680 | 0 |
| 12 | heavy | 1000 | 0.660 | 4.340 | True | 6.6x | 0.133 | 0 |
| 12 | heavy | 10000 | 2.544 | 35.725 | fallback | 14.0x | 5.856 | 0 |
| 14 | light | 1000 | 0.140 | 0.636 | True | 4.5x | 0.479 | 0 |
| 14 | light | 10000 | 1.370 | 3.663 | True | 2.7x | 24.495 | 0 |
| 14 | heavy | 1000 | 1.098 | 5.215 | True | 4.7x | 1.268 | 0 |
| 14 | heavy | 10000 | 7.199 | 43.540 | fallback | 6.0x | 19.310 | 0 |
| 16 | light | 1000 | 0.557 | 1.008 | True | 1.8x | 5.637 | 0 |
| 16 | light | 10000 | 5.348 | 6.089 | True | 1.1x | 65.907 | 0 |
| 16 | heavy | 1000 | 2.776 | 7.342 | True | 2.6x | 10.014 | 0 |
| 16 | heavy | 10000 | 27.693 | 62.920 | fallback | 2.3x | 164.086 | 0 |

Batched is faster than branching in every row: 1.1x (16 q, light, 10k) to 100x (3 q, heavy,
10k), and 2.3x at 16 q heavy 10k where branching falls back to one shot at a time.
Aer's density-matrix choice is faster than batched trajectories for n <= 10 (all rows except
10 q light 1k) and for 12 q heavy 1k; batched trajectories are faster in every other row from
10 q on (16 q heavy 10k: 27.7 s vs 164 s). Matching Aer's automatic density-matrix choice
for small noisy circuits is N3.
