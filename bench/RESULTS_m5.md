# M5 performance results — aer-metal after tuning

Same circuits and method as M3 (`bench_v1.py`; see `README.md`), same machine,
AC power. **Aer cold** = a fresh cold-CPU Aer run taken right after the metal run
(`run_m5_aer_cold.sh`: 45 s idle before each single Aer run, the best case for
Aer), 12–26 q. Every metal row was measured with the GPU idle (`gpu_util` <= 10 %).
Six Aer rows (random 20–26 q) first ran while another application was using the
GPU; they were discarded and measured again with the machine idle.

**Why Aer was re-run.** M3's cold Aer rows were 2.6–3.3x slower than a re-check
on the same machine (QFT 26 q: 5.92 s in M3, 2.12 s now; QV 26 q: 16.8 vs 6.1 s;
random 26 q: 10.1 vs 3.1 s). The M3 run did not record the power state, so the
cause is not established. Speedups against the M3 Aer numbers would be overstated,
so this table uses only fresh Aer rows. The *M3 metal* column is M3's cold run
(sustained run where cold is missing), for the before/after of the metal code.
It may carry the same unknown slowdown, mostly in its CPU-side lowering, so
*gain* is an upper bound. The clean measure of the code change is the same-run
A/B in `m5/blocking_26q.txt` and `tools/bench_blocking.py`: GPU time at 26 q,
unblocked vs blocked, QFT 265 -> 42 ms, QV 401 -> 144 ms, random 231 -> 93 ms.

What changed in M5: threadgroup-memory blocking (one memory pass applies
every gate whose targets lie in 12 local qubits), a phase-sum record for runs
of diagonal gates, 2-qubit fusion before blocking, a faster mat5 kernel,
~3–4x faster Python fusion, and GPU chunk sums for sampling.

## qft

| n | M3 metal wall | M5 metal wall | gain | M5 GPU (sim) | M5 lowering | Aer double cold | speedup | Aer single cold | speedup | fidelity |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 1.3 ms | 1.6 ms | 0.8x | 0.9 ms | 0.6 ms | – | – | – | – | 0.9999998 |
| 12 | 1.8 ms | 1.6 ms | 1.1x | 0.8 ms | 0.7 ms | 2.5 ms | 1.6x | 2.7 ms | 1.7x | 0.9999998 |
| 13 | – | 2.2 ms | – | 1.2 ms | 0.9 ms | – | – | – | – | 0.9999998 |
| 14 | 4.0 ms | 2.3 ms | 1.7x | 1.0 ms | 1.0 ms | 3.7 ms | 1.6x | 4.0 ms | 1.7x | 0.9999998 |
| 15 | – | 3.0 ms | – | 1.2 ms | 1.7 ms | – | – | – | – | 0.9999998 |
| 16 | 6.7 ms | 3.6 ms | 1.8x | 1.4 ms | 2.1 ms | 9.8 ms | 2.7x | 6.2 ms | 1.7x | 0.9999998 |
| 17 | 8.0 ms | 4.0 ms | 2.0x | 1.5 ms | 2.4 ms | 7.6 ms | 1.9x | 8.9 ms | 2.2x | 0.9999998 |
| 18 | 10.9 ms | 4.8 ms | 2.3x | 1.8 ms | 2.8 ms | 14.8 ms | 3.1x | 11.4 ms | 2.4x | 0.9999998 |
| 19 | 13.2 ms | 6.5 ms | 2.0x | 2.9 ms | 3.3 ms | 15.2 ms | 2.3x | 15.8 ms | 2.4x | 0.9999998 |
| 20 | 16.9 ms | 8.1 ms | 2.1x | 4.7 ms | 3.1 ms | 29.5 ms | 3.6x | 33.3 ms | 4.1x | 0.9999998 |
| 21 | – | 11.2 ms | – | 7.4 ms | 3.4 ms | – | – | – | – | 0.9999998 |
| 22 | 21.8 ms | 10.4 ms | 2.1x | 5.9 ms | 3.8 ms | 99.0 ms | 9.6x | 89.6 ms | 8.6x | 0.9999998 |
| 24 | 79.0 ms | 21.4 ms | 3.7x | 15.5 ms | 4.3 ms | 0.427 s | 19.9x | 0.399 s | 18.6x | 0.9999998 |
| 26 | 0.309 s | 74.6 ms | 4.1x | 63.9 ms | 5.4 ms | 2.12 s | 28.5x | 2.02 s | 27.1x | – |
| 28 | 2.02 s | 0.273 s | 7.4x | 0.249 s | 4.8 ms | – | – | – | – | – |
| 30 | 8.88 s | 1.08 s | 8.2x | 1.00 s | 6.9 ms | – | – | – | – | – |

## qv

| n | M3 metal wall | M5 metal wall | gain | M5 GPU (sim) | M5 lowering | Aer double cold | speedup | Aer single cold | speedup | fidelity |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 12.2 ms | 6.6 ms | 1.9x | 3.0 ms | 3.4 ms | – | – | – | – | 0.9999966 |
| 12 | 10.7 ms | 12.3 ms | 0.9x | 6.6 ms | 5.4 ms | 10.7 ms | 0.9x | 12.8 ms | 1.0x | 0.9999961 |
| 13 | – | 8.9 ms | – | 3.7 ms | 4.9 ms | – | – | – | – | 0.9999944 |
| 14 | 10.3 ms | 10.6 ms | 1.0x | 4.4 ms | 5.9 ms | 25.3 ms | 2.4x | 27.5 ms | 2.6x | 0.9999951 |
| 15 | – | 12.7 ms | – | 2.1 ms | 10.6 ms | – | – | – | – | 1.0000000 |
| 16 | 73.6 ms | 14.8 ms | 5.0x | 2.4 ms | 12.4 ms | 17.7 ms | 1.2x | 18.2 ms | 1.2x | 1.0000001 |
| 17 | 43.7 ms | 14.7 ms | 3.0x | 2.7 ms | 11.9 ms | 22.9 ms | 1.6x | 24.0 ms | 1.6x | 1.0000000 |
| 18 | 60.6 ms | 20.2 ms | 3.0x | 3.0 ms | 16.8 ms | 30.2 ms | 1.5x | 33.7 ms | 1.7x | 0.9999996 |
| 19 | 65.1 ms | 20.0 ms | 3.2x | 5.6 ms | 14.6 ms | 41.7 ms | 2.1x | 52.4 ms | 2.6x | 1.0000002 |
| 20 | 72.2 ms | 22.5 ms | 3.2x | 4.9 ms | 17.2 ms | 75.0 ms | 3.3x | 62.9 ms | 2.8x | 1.0000002 |
| 21 | – | 26.7 ms | – | 8.2 ms | 18.1 ms | – | – | – | – | 0.9999996 |
| 22 | 0.105 s | 32.3 ms | 3.2x | 8.8 ms | 23.1 ms | 0.240 s | 7.4x | 0.287 s | 8.9x | 1.0000004 |
| 24 | 0.195 s | 68.4 ms | 2.9x | 38.3 ms | 25.8 ms | 1.27 s | 18.6x | 0.971 s | 14.2x | 1.0000002 |
| 26 | 0.554 s | 0.213 s | 2.6x | 0.166 s | 31.6 ms | 6.09 s | 28.6x | 5.85 s | 27.5x | – |
| 28 | 2.55 s | 0.796 s | 3.2x | 0.738 s | 34.9 ms | – | – | – | – | – |
| 30 | 8.69 s | 3.47 s | 2.5x | 3.35 s | 43.0 ms | – | – | – | – | – |

## random

| n | M3 metal wall | M5 metal wall | gain | M5 GPU (sim) | M5 lowering | Aer double cold | speedup | Aer single cold | speedup | fidelity |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 5.6 ms | 3.6 ms | 1.6x | 2.1 ms | 1.3 ms | – | – | – | – | 0.9999980 |
| 12 | 7.0 ms | 9.1 ms | 0.8x | 4.9 ms | 3.2 ms | 5.4 ms | 0.6x | 5.6 ms | 0.6x | 0.9999961 |
| 13 | – | 9.1 ms | – | 6.1 ms | 2.8 ms | – | – | – | – | 0.9999957 |
| 14 | 10.2 ms | 8.5 ms | 1.2x | 6.0 ms | 2.5 ms | 11.5 ms | 1.3x | 12.1 ms | 1.4x | 0.9999966 |
| 15 | – | 3.0 ms | – | 0.9 ms | 1.9 ms | – | – | – | – | 1.0000002 |
| 16 | 30.3 ms | 7.8 ms | 3.9x | 2.1 ms | 5.5 ms | 12.8 ms | 1.6x | 10.8 ms | 1.4x | 0.9999993 |
| 17 | 23.1 ms | 9.7 ms | 2.4x | 2.9 ms | 6.8 ms | 15.7 ms | 1.6x | 14.0 ms | 1.4x | 0.9999989 |
| 18 | 26.2 ms | 9.3 ms | 2.8x | 2.7 ms | 6.4 ms | 21.8 ms | 2.4x | 15.0 ms | 1.6x | 0.9999988 |
| 19 | 30.3 ms | 11.8 ms | 2.6x | 4.7 ms | 6.8 ms | 33.1 ms | 2.8x | 22.6 ms | 1.9x | 0.9999993 |
| 20 | 39.4 ms | 17.2 ms | 2.3x | 8.8 ms | 8.0 ms | 55.6 ms | 3.2x | 55.0 ms | 3.2x | 0.9999986 |
| 21 | – | 16.6 ms | – | 6.0 ms | 10.2 ms | – | – | – | – | 0.9999993 |
| 22 | 27.9 ms | 12.9 ms | 2.2x | 6.8 ms | 5.3 ms | 70.0 ms | 5.4x | 63.0 ms | 4.9x | 0.9999998 |
| 24 | 0.113 s | 43.4 ms | 2.6x | 30.7 ms | 10.7 ms | 0.622 s | 14.3x | 0.618 s | 14.2x | 0.9999984 |
| 26 | 0.291 s | 0.133 s | 2.2x | 0.116 s | 10.4 ms | 3.08 s | 23.1x | 2.92 s | 21.9x | – |
| 28 | 1.22 s | 0.460 s | 2.6x | 0.429 s | 10.4 ms | – | – | – | – | – |
| 30 | 3.90 s | 1.58 s | 2.5x | 1.50 s | 9.9 ms | – | – | – | – | – |

GPU utilisation recorded at the metal measurements: max 10 %.

Above 26 q there are no fresh Aer rows. M3's sustained-load Aer double took
297 s (QFT), 754 s (QV) and 296 s (random) at 30 q; given the re-check above,
treat those as upper bounds, not as the reference.
