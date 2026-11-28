# N3 quick timing: density matrix on the GPU

Run 2026-11-28 10:36-10:42, `bench/n3_density_quick.py`, log `logs/n3_quick.log`. Apple M5 Max,
AC power, GPU utilisation 0 % before every cell (`max_gpu_util` column), nothing else running on the
GPU. Best of 3 back-to-back runs, wall time of `backend.run(...).result()` in seconds, warm (each
simulator object is used 3 times; the first run of a cell includes noise-model compilation).
Circuits: the N2 layered circuits (rx, rz on every qubit + cx brick, depth 5, measure all); noise
`light` = depolarizing 1e-3 / 1e-2 + 2 % readout, `heavy` = thermal relaxation (T1 50 us, T2 30 us,
1q 1 us / 2q 6 us) + 2 % readout. This is a quick check; the full protocol (cold-CPU Aer, power,
single precision Aer) is milestone N5.

| n | noise | shots | metal density_matrix | metal statevector (batched trajectories) | Aer density_matrix | Aer automatic (method) |
|---|---|---|---|---|---|---|
| 3 | light | 1000 | 0.0050 | 0.0040 | 0.0015 | 0.0021 (dm) |
| 3 | light | 10000 | 0.0074 | 0.0144 | 0.0042 | 0.0049 (dm) |
| 3 | heavy | 1000 | 0.0044 | 0.0374 | 0.0014 | 0.0014 (dm) |
| 3 | heavy | 10000 | 0.0069 | 0.0641 | 0.0045 | 0.0047 (dm) |
| 6 | light | 1000 | 0.0073 | 0.0065 | 0.0063 | 0.0060 (dm) |
| 6 | light | 10000 | 0.0086 | 0.0290 | 0.0101 | 0.0102 (dm) |
| 6 | heavy | 1000 | 0.0065 | 0.0557 | 0.0054 | 0.0054 (dm) |
| 6 | heavy | 10000 | 0.0098 | 0.2576 | 0.0087 | 0.0092 (dm) |
| 8 | light | 1000 | 0.0087 | 0.0111 | 0.0074 | 0.0098 (dm) |
| 8 | light | 10000 | 0.0111 | 0.0477 | 0.0109 | 0.0120 (dm) |
| 8 | heavy | 1000 | 0.0077 | 0.1211 | 0.0069 | 0.0089 (dm) |
| 8 | heavy | 10000 | 0.0105 | 0.4096 | 0.0146 | 0.0114 (dm) |
| 10 | light | 1000 | 0.0168 | 0.0135 | 0.0941 | 0.0240 (sv) |
| 10 | light | 10000 | 0.0161 | 0.1445 | 0.0831 | 0.0905 (dm) |
| 10 | heavy | 1000 | 0.0093 | 0.3923 | 0.0811 | 0.0331 (sv) |
| 10 | heavy | 10000 | 0.0193 | 0.8384 | 0.0842 | 0.0833 (dm) |
| 12 | light | 1000 | 0.0484 | 0.0293 | 2.7466 | 0.0736 (sv) |
| 12 | light | 10000 | 0.0494 | 0.5281 | 2.8566 | 3.1075 (dm) |
| 12 | heavy | 1000 | 0.0449 | 0.5277 | 3.0231 | 0.1072 (sv) |
| 12 | heavy | 10000 | 0.0484 | 2.3872 | 3.6581 | 3.1189 (dm) |

Findings:
- Up to 8 qubits everything takes milliseconds; the GPU density matrix is within ~1.5x of
  Aer's (3 q: 4-7 ms vs 1.5-4.5 ms, Python overhead per run), and 3-40x faster than our own
  trajectories for heavy noise.
- From 10 qubits the GPU density matrix wins clearly: 10 q 4.4-8.7x faster than Aer's density
  matrix, 12 q 57-76x faster (0.045-0.049 s vs 2.7-3.7 s).
- With `method="automatic"`, which follows Aer's rule (density matrix only if shots > 2^n), the
  12 q / 10000-shot cases run as a density matrix here in 0.049 s vs Aer automatic's 3.1 s (64x).
- Aer's rule is tuned for its CPU. On the GPU the density matrix is also faster than our
  trajectories at 10-12 q with 1000 shots under heavy noise (0.009 vs 0.39 s at 10 q, 0.045 vs
  0.53 s at 12 q), cases where the rule picks the statevector. aer-metal keeps Aer's rule (faithful
  port); `method="density_matrix"` is the faster choice there. To be revisited with the N5 data.
