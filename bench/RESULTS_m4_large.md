# M4 results: large states on one GPU (metal only)

Apple M5 Max (40-core GPU, 128 GB unified memory), complex64 state in ONE MTLBuffer
(maxBufferLength 80.6 GiB, so no chunking). One process per row, 1 rep, circuits as in
bench_v1 (QFT on H|0>, QuantumVolume depth n, random depth 20; transpiled to the
bench basis). `bench/run_m4_large.sh`; raw: `bench/results_m4_large.csv`.

| family | n | state GiB | wall s | GPU sim s | lowering s | ops in -> fused | peak footprint GiB |
|---|---|---|---|---|---|---|---|
| qft | 30 (M3) | 8 | 8.88 | 8.78 | 0.10 | 540 -> 172 | - |
| qft | 31 | 16 | 11.89 | 11.72 | 0.03 | 572 -> 181 | 16.2 |
| qft | 32 | 32 | 25.52 | 25.19 | 0.03 | 608 -> 192 | 32.2 |
| qft | 33 | 64 | 53.16 | 52.55 | 0.03 | 642 -> 202 | 64.2 |
| qv | 30 (M3) | 8 | 8.69 | 8.41 | 0.28 | 4950 -> 261 | - |
| qv | 31 | 16 | 18.17 | 17.82 | 0.19 | 5115 -> 277 | 16.2 |
| qv | 32 | 32 | 41.24 | 40.71 | 0.24 | 5632 -> 309 | 32.2 |
| qv | 33 | 64 | 81.70 | 80.94 | 0.23 | 5808 -> 308 | 64.2 |
| random | 30 (M3) | 8 | 3.90 | 3.71 | 0.19 | 1168 -> 110 | - |
| random | 31 | 16 | 8.87 | 8.67 | 0.05 | 1332 -> 131 | 16.2 |
| random | 32 | 32 | 16.41 | 16.07 | 0.05 | 1238 -> 120 | 32.2 |
| random | 33 | 64 | 14.79 | 14.23 | 0.03 | 917 -> 50 | 64.2 |

Aer CPU at 30 q for comparison (M3, sustained-load regime, all cores):
- qft: Aer double 297 s vs metal 8.9 s (33x)
- qv: Aer double 754 s vs metal 8.7 s (87x)
- random: Aer double 296 s vs metal 3.9 s (76x)

Notes: time roughly doubles per added qubit (memory-bandwidth bound: every gate
streams the whole state). `random` uses a different random circuit per n (seed 4321+n),
so its rows are not a scaling series (random 33 has only 917 ops -> 50 fused). The 30 q
rows come from the long-running M3 process; 31-33 q are fresh processes (first touch of
the buffer included).

## Correctness at 31-33 q (analytic references, `tools/big_check.py`)

Run through MetalSimulator (transpile + fusion + GPU); one process per check.

| n | check | ok | wall s | error | peak RSS GiB | notes |
|---|---|---|---|---|---|---|
| 31 | ghz | True | 3.85 | 1.2e-08 | 16.08 | 2000 shots sampled by host scan |
| 31 | qft | True | 10.78 | 1.3e-06 | 0.09 |  |
| 31 | prod | True | 2.5 | 1.6e-07 | 0.09 |  |
| 31 | dyn | True | 15.72 | - | 0.09 | per-shot from GPU copy of prefix, 4 shots |
| 32 | ghz | True | 7.74 | 1.2e-08 | 32.08 | 2000 shots sampled by host scan |
| 32 | qft | True | 22.69 | 1.2e-06 | 0.09 |  |
| 32 | prod | True | 5.19 | 1.3e-07 | 0.09 |  |
| 32 | dyn | True | 31.85 | - | 0.09 | per-shot from GPU copy of prefix, 4 shots |
| 33 | ghz | True | 17.59 | 1.2e-08 | 64.04 | 2000 shots sampled by host scan |
| 33 | qft | True | 48.93 | 1.3e-06 | 0.08 |  |
| 33 | prod | True | 10.9 | 2.0e-07 | 0.09 |  |
| 33 | dyn | True | 78.21 | - | 0.09 | prefix re-simulated per shot, 4 shots |

error = max |amp - exact| relative to the amplitude scale (qft/prod) or absolute
(ghz). Peak RSS counts only CPU-touched pages; the GPU-only checks keep it near 0
while the process footprint is the full state (see table above).

Aer double at 31 q was not run (16 GiB state x2 = 32 GiB would fit, but the
30 q runs already took 5-13 min each and 31 q roughly doubles that).
