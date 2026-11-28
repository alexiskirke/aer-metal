# Large states (31–33 q) with blocking (M5) vs without (M4)

Same circuits and runner as `RESULTS_m4_large.md` (`run_m4_large.sh`, one process per row,
1 rep, first touch of the buffer included), run with
`OUT=bench/results_m5_large.csv TAG=bench_m5_large BENCH_ARGS="--gpu-idle 10 --gpu-idle-timeout 300 --require-ac"`.
A first pass was discarded because another application was using the GPU at the time
(gpu_util 77–98 % at row start). The M4 rows did not record GPU utilisation, and another
application may have been using the GPU at the time, so *gain* is uncertain.
Every M5 row: AC power, GPU utilisation 0 % at start. Peak footprint = state + 0.2 GiB.

| family | n | M4 wall (no blocking) | M5 wall | gain | M5 GPU s | lowering s | fused ops |
|---|---|---|---|---|---|---|---|
| qft | 31 | 11.9 s | 2.24 s | 5.3x | 2.08 | 0.007 | 7 |
| qft | 32 | 25.5 s | 4.46 s | 5.7x | 4.16 | 0.008 | 7 |
| qft | 33 | 53.2 s | 10.18 s | 5.2x | 9.61 | 0.009 | 7 |
| qv | 31 | 18.2 s | 7.23 s | 2.5x | 7.03 | 0.049 | 44 |
| qv | 32 | 41.2 s | 16.53 s | 2.5x | 16.19 | 0.050 | 50 |
| qv | 33 | 81.7 s | 35.32 s | 2.3x | 34.68 | 0.053 | 50 |
| random | 31 | 8.9 s | 3.82 s | 2.3x | 3.66 | 0.012 | 23 |
| random | 32 | 16.4 s | 7.09 s | 2.3x | 6.79 | 0.012 | 20 |
| random | 33 | 14.8 s | 7.43 s | 2.0x | 6.85 | 0.007 | 10 |

Correctness with blocking at 33 q (`tools/run_big.sh 33`, analytic references): ghz ok
(4.7 s incl. 2000 shots), qft ok (8.6 s, relative amplitude error 1.1e-6), prod ok (5.5 s),
dyn ok (65.4 s, prefix re-simulated per shot). Run 00:12–00:14, GPU otherwise idle. `random` uses a different circuit per n.
