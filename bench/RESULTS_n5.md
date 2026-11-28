# N5 noisy-simulation benchmark: aer-metal vs Qiskit Aer

## Findings

**Conditions.** Apple M5 Max (18 CPU cores, 40-core GPU, 128 GB), macOS 26.4, arm64 CPython
3.12.13, qiskit 2.6.2, qiskit-aer 0.18.4. On AC power for every row. Before each metal cell
the GPU had to be idle (utilisation <= 5 %, three readings in a row), and the reading is
recorded per row. Before each Aer cell the machine idled for min(45 s, previous Aer run), so
long Aer runs start on a cool CPU (see the thermal-throttling finding in docs/REPORT.md).
Aer ran on all cores with its default options. All circuits were transpiled once to
rz/sx/x/cx + measure, so every backend runs the same circuit. Light noise = depolarizing
1e-3 / 1e-2 + 2 % readout; heavy noise = thermal relaxation (T1 50 us, T2 30 us) + 2 % readout.

**Re-run of the heavy-noise trajectory rows.** After the main run, a reset in batched
trajectories was moved onto the GPU (outcome drawn by a GPU kernel instead of a host round
trip). Heavy noise is thermal relaxation with T2 < T1, which Aer writes as a mixture with
reset terms, so every noisy gate can trigger resets. The `metal_batched` and
`metal_branching` heavy rows were measured again with the new code
(`bench/results_n5_b.csv`, 17:24-17:49, all 120 rows valid). The tables below use the
re-run (cells marked `*`); the before/after table is at the end.
- `metal_batched`, heavy noise, 6-16 qubits: 1.8-37x faster than before. The gain is
  largest at 1000 shots on 10 qubits (28-37x); at 10000 shots it is 1.8-7.8x. At 18-20 qubits
  nothing changed, because trajectories are batched only up to 16 qubits and those cells
  run with shot branching.
- `metal_branching` is unchanged (1.0x within run-to-run noise), as expected: it does not
  use the batched path.
- The qft 14 q heavy 10000-shot `metal_batched` cell has no valid "before" value: its
  original measurement fell into a pause of the run, and the re-measurement (17:06) already
  used the new code.

**Who wins (metal automatic vs Aer automatic, both applying Aer's rule).**
- 6-8 qubits: 0.5-1.5x. Both take milliseconds; metal's fixed per-run costs (Python-side
  lowering and GPU dispatch) are of the same size as the whole simulation.
- 10-16 qubits: metal is faster in every cell, 1.2-94x. The large factors come from the
  density matrix (12 q, 10000 shots: 0.04-0.06 s on the GPU vs 1.1-5.8 s for Aer's density
  matrix). Before the GPU reset, heavy noise at 1000 shots on 10-14 qubits was the
  exception (0.1-0.9x); after it, 1.7-3.5x.
- 18-20 qubits: metal is faster, 1.6-10.5x. Aer's larger cells exceeded the 120 s per-series
  budget and were skipped.

**Density matrix vs trajectories on the GPU.** Aer's rule picks trajectories when
shots <= 2^n. On the GPU the density matrix is often faster there too, up to 20x
(qv heavy 14 q 10000 shots: 8.2 s vs 0.41 s; see the table near the end). We keep Aer's rule
for `method="automatic"`, so that the same circuit chooses the same method as Aer, and
document `method="density_matrix"` as the faster explicit choice at 10-14 qubits.

**Not batched above 16 qubits.** At n > 16, `metal_batched` runs shot branching. When the
branches don't fit in memory it falls back to one trajectory at a time (qv 22 q light
1000 shots: 140 s).

**Run-to-run spread of long single runs.** Rows over 2 s are one run. Two back-to-back
measurements of the same code path (qft 18 q heavy 1000 shots, `metal_batched` and
`metal_branching` both run shot branching there) took 55.9 s and 44.4 s. Treat
differences under ~25 % between single long runs as noise. The cause was not investigated.

## Data

Source `bench/results_n5.csv` (840 rows, 506 valid ok rows, 0 invalid ok rows; run 2026-11-28 13:31:08 .. 2026-11-28 17:16:46). Script `bench/bench_n5.py` (protocol in its docstring). Wall time of `run(...).result()` in seconds, best of up to 3 back-to-back runs (one run if >= 2 s). `-` = skipped (over the per-series budget or density matrix > 16 q); `[x]` = measured but invalid (GPU busy or not on AC).

Cells marked `*` come from the later re-run `bench/results_n5_b.csv` (120 rows, run 2026-11-28 17:24:31 .. 2026-11-28 17:49:45) and replace the original measurement; the before/after table is at the end.

Speed-up columns (Aer time / metal time, > 1 = metal faster): best metal method vs best Aer method (any precision), and metal automatic-equivalent / Aer automatic (Aer's rule: density matrix when shots > 2^n, else statevector trajectories; metal's own `automatic` applies the same rule).

## layered / light / 1000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.010 | 0.235 | 0.008 | 0.015 | 0.015 | 0.006 | 0.006 | 0.8x (dm vs dm_double) | 0.8x |
| 8 | 0.014 | 0.420 | 0.010 | 0.022 | 0.026 | 0.007 | 0.008 | 0.7x (dm vs dm_double) | 0.7x |
| 10 | 0.015 | 0.689 | 0.016 | 0.041 | 0.043 | 0.108 | 0.105 | 2.8x (batched vs sv_double) | 2.8x |
| 12 | 0.048 | 0.983 | 0.047 | 0.133 | 0.156 | 3.628 | 2.425 | 2.8x (dm vs sv_double) | 2.8x |
| 14 | 0.251 | 1.331 | 0.635 | 1.056 | 1.052 | 82.2 | 72.1 | 4.2x (batched vs sv_single) | 4.2x |
| 16 | 1.097 | 1.897 | 12.3 | 4.007 | 3.838 | - | - | 3.5x (batched vs sv_single) | 3.7x |
| 18 | 3.614 | 3.597 | - | 28.5 | 27.8 | - | - | 7.7x (branching vs sv_single) | 7.9x |
| 20 | 12.3 | 12.5 | - | 129.2 | 103.2 | - | - | 8.4x (batched vs sv_single) | 10.5x |
| 22 | 33.3 | 33.4 | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## layered / light / 10000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.034 | 1.125 | 0.013 | 0.137 | 0.137 | 0.010 | 0.012 | 0.8x (dm vs dm_double) | 0.8x |
| 8 | 0.059 | 2.310 | 0.012 | 0.204 | 0.294 | 0.013 | 0.018 | 1.1x (dm vs dm_double) | 1.1x |
| 10 | 0.251 | 3.690 | 0.019 | 0.443 | 0.789 | 0.092 | 0.117 | 4.8x (dm vs dm_double) | 4.8x |
| 12 | 0.992 | 5.693 | 0.055 | 3.821 | 3.518 | 2.779 | 2.519 | 46.0x (dm vs dm_single) | 50.7x |
| 14 | 2.717 | 8.459 | 0.639 | 20.3 | 16.3 | 61.0 | 56.5 | 25.5x (dm vs sv_single) | 7.5x |
| 16 | 10.9 | 32.0 | 11.6 | 58.5 | 54.2 | - | - | 5.0x (batched vs sv_single) | 5.4x |
| 18 | 56.1 | - | - | - | - | - | - |  |  |
| 20 | - | - | - | - | - | - | - |  |  |
| 22 | - | - | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## layered / heavy / 1000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.011* | 2.980* | 0.010 | 0.017 | 0.017 | 0.006 | 0.007 | 0.6x (dm vs dm_double) | 0.6x |
| 8 | 0.015* | 4.108* | 0.012 | 0.026 | 0.026 | 0.008 | 0.008 | 0.7x (dm vs dm_double) | 0.7x |
| 10 | 0.020* | 5.269* | 0.015 | 0.052 | 0.054 | 0.136 | 0.110 | 3.5x (dm vs sv_double) | 2.6x |
| 12 | 0.081* | 6.618* | 0.053 | 0.186 | 0.259 | 3.731 | 2.655 | 3.5x (dm vs sv_double) | 2.3x |
| 14 | 0.505* | 8.073* | 0.636 | 1.362 | 1.043 | 57.7 | 54.1 | 2.1x (batched vs sv_single) | 2.7x |
| 16 | 2.207* | 10.9* | 11.5 | 7.902 | 7.676 | - | - | 3.5x (batched vs sv_single) | 3.6x |
| 18 | 19.5* | 19.0* | - | 80.6 | 48.3 | - | - | 2.5x (branching vs sv_single) | 4.1x |
| 20 | 58.1* | 58.2* | - | - | - | - | - |  |  |
| 22 | - | - | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## layered / heavy / 10000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.057* | 25.5* | 0.012 | 0.157 | 0.160 | 0.010 | 0.012 | 0.9x (dm vs dm_double) | 0.9x |
| 8 | 0.089* | 33.3* | 0.013 | 0.260 | 0.614 | 0.013 | 0.018 | 1.0x (dm vs dm_double) | 1.0x |
| 10 | 0.388* | - | 0.019 | 0.591 | 0.924 | 0.084 | 0.141 | 4.5x (dm vs dm_double) | 4.5x |
| 12 | 1.727* | - | 0.052 | 5.122 | 5.142 | 2.749 | 2.835 | 52.5x (dm vs dm_double) | 52.5x |
| 14 | 4.893* | - | 0.644 | 22.9 | 20.1 | 57.6 | 54.0 | 31.2x (dm vs sv_single) | 4.7x |
| 16 | 21.7* | - | 11.7 | 97.6 | 107.4 | - | - | 8.4x (dm vs sv_double) | 4.5x |
| 18 | 176.8* | - | - | - | - | - | - |  |  |
| 20 | - | - | - | - | - | - | - |  |  |
| 22 | - | - | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## qv / light / 1000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.015 | 0.647 | 0.009 | 0.023 | 0.025 | 0.015 | 0.021 | 1.5x (dm vs dm_double) | 1.5x |
| 8 | 0.014 | 1.173 | 0.013 | 0.032 | 0.040 | 0.007 | 0.007 | 0.5x (dm vs dm_double) | 0.5x |
| 10 | 0.018 | 1.690 | 0.016 | 0.064 | 0.074 | 0.059 | 0.056 | 3.5x (dm vs dm_single) | 3.5x |
| 12 | 0.070 | 2.350 | 0.038 | 0.221 | 0.316 | 1.926 | 1.190 | 5.8x (dm vs sv_double) | 3.2x |
| 14 | 0.421 | 3.308 | 0.405 | 2.558 | 2.032 | 43.3 | 38.3 | 5.0x (dm vs sv_single) | 6.1x |
| 16 | 1.853 | 4.130 | 6.503 | 2.133 | 2.468 | - | - | 1.2x (batched vs sv_double) | 1.2x |
| 18 | 7.401 | 7.412 | - | 17.4 | 17.2 | - | - | 2.3x (batched vs sv_single) | 2.4x |
| 20 | 22.4 | 23.0 | - | 152.0 | 109.3 | - | - | 4.9x (batched vs sv_single) | 6.8x |
| 22 | 140.3 | 137.8 | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## qv / light / 10000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.054 | 3.813 | 0.012 | 0.224 | 0.449 | 0.016 | 0.029 | 1.4x (dm vs dm_double) | 1.4x |
| 8 | 0.089 | 7.109 | 0.013 | 0.335 | 0.535 | 0.014 | 0.015 | 1.0x (dm vs dm_double) | 1.0x |
| 10 | 0.385 | 60.0 | 0.018 | 1.185 | 1.218 | 0.047 | 0.052 | 2.7x (dm vs dm_double) | 2.7x |
| 12 | 1.623 | - | 0.041 | 6.582 | 6.543 | 1.117 | 1.522 | 27.3x (dm vs dm_double) | 27.3x |
| 14 | 4.595 | - | 0.402 | 29.3 | 23.9 | 28.7 | 25.9 | 59.6x (dm vs sv_single) | 6.4x |
| 16 | 18.4 | - | 6.444 | 40.4 | 39.3 | - | - | 6.1x (dm vs sv_single) | 2.2x |
| 18 | 75.4 | - | - | - | - | - | - |  |  |
| 20 | - | - | - | - | - | - | - |  |  |
| 22 | - | - | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## qv / heavy / 1000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.017* | 5.387* | 0.008 | 0.027 | 0.040 | 0.011 | 0.011 | 1.4x (dm vs dm_single) | 1.4x |
| 8 | 0.024* | 7.085* | 0.011 | 0.039 | 0.040 | 0.009 | 0.008 | 0.7x (dm vs dm_single) | 0.8x |
| 10 | 0.032* | 8.977* | 0.016 | 0.079 | 0.088 | 0.051 | 0.065 | 3.2x (dm vs dm_double) | 2.5x |
| 12 | 0.131* | 11.1* | 0.041 | 0.287 | 0.506 | 1.865 | 1.270 | 7.0x (dm vs sv_double) | 2.2x |
| 14 | 0.834* | 13.3* | 0.398 | 2.210 | 2.191 | 26.4 | 25.8 | 5.5x (dm vs sv_single) | 2.6x |
| 16 | 3.642* | 18.2* | 6.477 | 9.298 | 9.199 | - | - | 2.5x (batched vs sv_single) | 2.6x |
| 18 | 32.0* | 29.7* | - | 99.5 | 70.1 | - | - | 2.4x (branching vs sv_single) | 3.1x |
| 20 | - | 88.9* | - | - | - | - | - |  |  |
| 22 | - | - | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## qv / heavy / 10000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.098* | 42.0* | 0.011 | 0.247 | 0.353 | 0.017 | 0.025 | 1.5x (dm vs dm_double) | 1.5x |
| 8 | 0.137* | - | 0.012 | 0.449 | 0.637 | 0.013 | 0.012 | 1.1x (dm vs dm_single) | 1.1x |
| 10 | 0.625* | - | 0.016 | 1.572 | 1.663 | 0.048 | 0.052 | 2.9x (dm vs dm_double) | 2.9x |
| 12 | 2.868* | - | 0.039 | 9.073 | 8.943 | 1.172 | 1.312 | 30.2x (dm vs dm_double) | 30.2x |
| 14 | 8.181* | - | 0.405 | 34.8 | 31.7 | 28.5 | 26.1 | 64.3x (dm vs dm_single) | 4.3x |
| 16 | 36.4* | - | 6.428 | - | - | - | - |  |  |
| 18 | - | - | - | - | - | - | - |  |  |
| 20 | - | - | - | - | - | - | - |  |  |
| 22 | - | - | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## qft / light / 1000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.007 | 0.157 | 0.009 | 0.010 | 0.011 | 0.006 | 0.007 | 0.9x (batched vs dm_double) | 0.7x |
| 8 | 0.012 | 0.450 | 0.010 | 0.016 | 0.017 | 0.008 | 0.009 | 0.8x (dm vs dm_double) | 0.8x |
| 10 | 0.015 | 0.962 | 0.015 | 0.035 | 0.036 | 0.118 | 0.117 | 2.3x (batched vs sv_double) | 2.3x |
| 12 | 0.045 | 1.754 | 0.058 | 0.120 | 0.232 | 6.164 | 5.362 | 2.6x (batched vs sv_double) | 2.6x |
| 14 | 0.300 | 3.372 | 0.930 | 1.205 | 1.115 | 144.0 | 122.3 | 3.7x (batched vs sv_single) | 4.0x |
| 16 | 1.478 | 5.132 | 18.5 | 5.846 | 5.870 | - | - | 4.0x (batched vs sv_double) | 4.0x |
| 18 | 9.247 | 8.961 | - | 29.1 | 27.8 | - | - | 3.1x (branching vs sv_single) | 3.2x |
| 20 | 28.2 | 27.4 | - | 160.7 | 130.1 | - | - | 4.7x (branching vs sv_single) | 5.7x |
| 22 | 99.0 | 100.1 | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## qft / light / 10000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.029 | 0.833 | 0.011 | 0.083 | 0.099 | 0.012 | 0.017 | 1.1x (dm vs dm_double) | 1.1x |
| 8 | 0.051 | 2.586 | 0.012 | 0.147 | 0.193 | 0.017 | 0.019 | 1.4x (dm vs dm_double) | 1.4x |
| 10 | 0.222 | 17.3 | 0.018 | 0.381 | 0.779 | 0.114 | 0.123 | 6.4x (dm vs dm_double) | 6.4x |
| 12 | 1.002 | 19.5 | 0.062 | 3.379 | 3.217 | 5.257 | 4.983 | 52.0x (dm vs sv_single) | 84.9x |
| 14 | 3.162 | 54.2 | 0.927 | 19.5 | 17.9 | 124.3 | 118.4 | 19.3x (dm vs sv_single) | 6.2x |
| 16 | 14.9 | - | 18.8 | 143.4 | 65.5 | - | - | 4.4x (batched vs sv_single) | 9.7x |
| 18 | 61.7 | - | - | - | - | - | - |  |  |
| 20 | - | - | - | - | - | - | - |  |  |
| 22 | - | - | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## qft / heavy / 1000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.009* | 2.610* | 0.008 | 0.015 | 0.015 | 0.005 | 0.006 | 0.7x (dm vs dm_double) | 0.7x |
| 8 | 0.019* | 4.552* | 0.009 | 0.026 | 0.026 | 0.010 | 0.011 | 1.0x (dm vs dm_double) | 1.0x |
| 10 | 0.025* | 7.125* | 0.014 | 0.054 | 0.056 | 0.125 | 0.116 | 3.8x (dm vs sv_double) | 2.1x |
| 12 | 0.117* | 10.6* | 0.059 | 0.202 | 0.434 | 6.068 | 4.954 | 3.4x (dm vs sv_double) | 1.7x |
| 14 | 0.825* | 14.5* | 0.920 | 2.877 | 2.305 | 154.7 | 155.9 | 2.8x (batched vs sv_single) | 3.5x |
| 16 | 4.084* | 23.1* | 18.8 | 18.1 | 17.8 | - | - | 4.4x (batched vs sv_single) | 4.4x |
| 18 | 55.9* | 44.4* | - | 88.1 | 87.3 | - | - | 2.0x (branching vs sv_single) | 1.6x |
| 20 | - | - | - | - | - | - | - |  |  |
| 22 | - | - | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## qft / heavy / 10000 shots

| n | metal_batched | metal_branching | metal_dm | aer_sv_double | aer_sv_single | aer_dm_double | aer_dm_single | best metal / best Aer | auto vs auto |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.052* | 24.3* | 0.010 | 0.142 | 0.228 | 0.012 | 0.013 | 1.2x (dm vs dm_double) | 1.2x |
| 8 | 0.096* | 40.8* | 0.011 | 0.486 | 0.386 | 0.013 | 0.013 | 1.1x (dm vs dm_single) | 1.1x |
| 10 | 0.464* | - | 0.017 | 0.751 | 0.897 | 0.101 | 0.123 | 5.9x (dm vs dm_double) | 5.9x |
| 12 | 2.463* | - | 0.062 | 7.438 | 6.801 | 5.838 | 5.318 | 85.8x (dm vs dm_single) | 94.2x |
| 14 | 8.006* | - | 0.926 | 42.7 | 40.9 | 159.9 | 154.5 | 44.1x (dm vs sv_single) | 5.3x |
| 16 | 40.6* | - | 20.9 | - | - | - | - |  |  |
| 18 | - | - | - | - | - | - | - |  |  |
| 20 | - | - | - | - | - | - | - |  |  |
| 22 | - | - | - | - | - | - | - |  |  |
| 24 | - | - | - | - | - | - | - |  |  |

## Where the GPU density matrix beats GPU trajectories although Aer's rule picks trajectories

| family | noise | shots | n | trajectories / density matrix |
|---|---|---|---|---|
| layered | light | 1000 | 12 | 1.0x |
| layered | light | 10000 | 14 | 4.2x |
| layered | heavy | 1000 | 10 | 1.3x |
| layered | heavy | 1000 | 12 | 1.5x |
| layered | heavy | 10000 | 14 | 7.6x |
| layered | heavy | 10000 | 16 | 1.9x |
| qv | light | 1000 | 10 | 1.1x |
| qv | light | 1000 | 12 | 1.8x |
| qv | light | 1000 | 14 | 1.0x |
| qv | light | 10000 | 14 | 11.4x |
| qv | light | 10000 | 16 | 2.9x |
| qv | heavy | 1000 | 10 | 2.0x |
| qv | heavy | 1000 | 12 | 3.2x |
| qv | heavy | 1000 | 14 | 2.1x |
| qv | heavy | 10000 | 14 | 20.2x |
| qv | heavy | 10000 | 16 | 5.7x |
| qft | light | 10000 | 14 | 3.4x |
| qft | heavy | 1000 | 10 | 1.8x |
| qft | heavy | 1000 | 12 | 2.0x |
| qft | heavy | 10000 | 14 | 8.6x |
| qft | heavy | 10000 | 16 | 1.9x |

## Before / after the re-run

Wall seconds; `-` = skipped. speed-up = before / after. Code change at 2026-11-28 17:05:30.

| family | noise | shots | n | backend | before | after | speed-up |
|---|---|---|---|---|---|---|---|
| layered | heavy | 1000 | 6 | metal_batched | 0.074 | 0.011 | 7.0x |
| layered | heavy | 1000 | 8 | metal_batched | 0.169 | 0.015 | 11.2x |
| layered | heavy | 1000 | 10 | metal_batched | 0.563 | 0.020 | 28.2x |
| layered | heavy | 1000 | 12 | metal_batched | 0.761 | 0.081 | 9.4x |
| layered | heavy | 1000 | 14 | metal_batched | 1.441 | 0.505 | 2.9x |
| layered | heavy | 1000 | 16 | metal_batched | 4.080 | 2.207 | 1.8x |
| layered | heavy | 1000 | 18 | metal_batched | 20.0 | 19.5 | 1.0x |
| layered | heavy | 1000 | 20 | metal_batched | 55.3 | 58.1 | 1.0x |
| layered | heavy | 1000 | 6 | metal_branching | 2.890 | 2.980 | 1.0x |
| layered | heavy | 1000 | 8 | metal_branching | 4.082 | 4.108 | 1.0x |
| layered | heavy | 1000 | 10 | metal_branching | 5.134 | 5.269 | 1.0x |
| layered | heavy | 1000 | 12 | metal_branching | 6.667 | 6.618 | 1.0x |
| layered | heavy | 1000 | 14 | metal_branching | 7.811 | 8.073 | 1.0x |
| layered | heavy | 1000 | 16 | metal_branching | 10.5 | 10.9 | 1.0x |
| layered | heavy | 1000 | 18 | metal_branching | 19.3 | 19.0 | 1.0x |
| layered | heavy | 1000 | 20 | metal_branching | 55.7 | 58.2 | 1.0x |
| layered | heavy | 10000 | 6 | metal_batched | 0.372 | 0.057 | 6.5x |
| layered | heavy | 10000 | 8 | metal_batched | 0.579 | 0.089 | 6.5x |
| layered | heavy | 10000 | 10 | metal_batched | 1.215 | 0.388 | 3.1x |
| layered | heavy | 10000 | 12 | metal_batched | 3.609 | 1.727 | 2.1x |
| layered | heavy | 10000 | 14 | metal_batched | 9.799 | 4.893 | 2.0x |
| layered | heavy | 10000 | 16 | metal_batched | 40.0 | 21.7 | 1.8x |
| layered | heavy | 10000 | 18 | metal_batched | - | 176.8 |  |
| layered | heavy | 10000 | 6 | metal_branching | 25.2 | 25.5 | 1.0x |
| layered | heavy | 10000 | 8 | metal_branching | 32.9 | 33.3 | 1.0x |
| qv | heavy | 1000 | 6 | metal_batched | 0.126 | 0.017 | 7.7x |
| qv | heavy | 1000 | 8 | metal_batched | 0.285 | 0.024 | 11.8x |
| qv | heavy | 1000 | 10 | metal_batched | 0.957 | 0.032 | 30.1x |
| qv | heavy | 1000 | 12 | metal_batched | 1.263 | 0.131 | 9.6x |
| qv | heavy | 1000 | 14 | metal_batched | 2.494 | 0.834 | 3.0x |
| qv | heavy | 1000 | 16 | metal_batched | 6.643 | 3.642 | 1.8x |
| qv | heavy | 1000 | 18 | metal_batched | 31.5 | 32.0 | 1.0x |
| qv | heavy | 1000 | 6 | metal_branching | 5.188 | 5.387 | 1.0x |
| qv | heavy | 1000 | 8 | metal_branching | 6.995 | 7.085 | 1.0x |
| qv | heavy | 1000 | 10 | metal_branching | 8.707 | 8.977 | 1.0x |
| qv | heavy | 1000 | 12 | metal_branching | 10.7 | 11.1 | 1.0x |
| qv | heavy | 1000 | 14 | metal_branching | 12.2 | 13.3 | 0.9x |
| qv | heavy | 1000 | 16 | metal_branching | 17.3 | 18.2 | 1.0x |
| qv | heavy | 1000 | 18 | metal_branching | 30.7 | 29.7 | 1.0x |
| qv | heavy | 1000 | 20 | metal_branching | - | 88.9 |  |
| qv | heavy | 10000 | 6 | metal_batched | 0.642 | 0.098 | 6.6x |
| qv | heavy | 10000 | 8 | metal_batched | 0.985 | 0.137 | 7.2x |
| qv | heavy | 10000 | 10 | metal_batched | 2.107 | 0.625 | 3.4x |
| qv | heavy | 10000 | 12 | metal_batched | 5.940 | 2.868 | 2.1x |
| qv | heavy | 10000 | 14 | metal_batched | 16.1 | 8.181 | 2.0x |
| qv | heavy | 10000 | 16 | metal_batched | 66.5 | 36.4 | 1.8x |
| qv | heavy | 10000 | 6 | metal_branching | 41.0 | 42.0 | 1.0x |
| qft | heavy | 1000 | 6 | metal_batched | 0.073 | 0.009 | 7.9x |
| qft | heavy | 1000 | 8 | metal_batched | 0.208 | 0.019 | 10.9x |
| qft | heavy | 1000 | 10 | metal_batched | 0.942 | 0.025 | 37.1x |
| qft | heavy | 1000 | 12 | metal_batched | 1.409 | 0.117 | 12.1x |
| qft | heavy | 1000 | 14 | metal_batched | 3.016 | 0.825 | 3.7x |
| qft | heavy | 1000 | 16 | metal_batched | 8.817 | 4.084 | 2.2x |
| qft | heavy | 1000 | 18 | metal_batched | 44.9 | 55.9 | 0.8x |
| qft | heavy | 1000 | 6 | metal_branching | 2.612 | 2.610 | 1.0x |
| qft | heavy | 1000 | 8 | metal_branching | 4.606 | 4.552 | 1.0x |
| qft | heavy | 1000 | 10 | metal_branching | 7.008 | 7.125 | 1.0x |
| qft | heavy | 1000 | 12 | metal_branching | 10.5 | 10.6 | 1.0x |
| qft | heavy | 1000 | 14 | metal_branching | 14.1 | 14.5 | 1.0x |
| qft | heavy | 1000 | 16 | metal_branching | 22.7 | 23.1 | 1.0x |
| qft | heavy | 1000 | 18 | metal_branching | 42.8 | 44.4 | 1.0x |
| qft | heavy | 10000 | 6 | metal_batched | 0.365 | 0.052 | 7.0x |
| qft | heavy | 10000 | 8 | metal_batched | 0.748 | 0.096 | 7.8x |
| qft | heavy | 10000 | 10 | metal_batched | 1.868 | 0.464 | 4.0x |
| qft | heavy | 10000 | 12 | metal_batched | 5.981 | 2.463 | 2.4x |
| qft | heavy | 10000 | 14 | metal_batched | n/a (7.989 measured 17:06, after the change) | 8.006 |  |
| qft | heavy | 10000 | 16 | metal_batched | 86.7 | 40.6 | 2.1x |
| qft | heavy | 10000 | 6 | metal_branching | 23.5 | 24.3 | 1.0x |
| qft | heavy | 10000 | 8 | metal_branching | 40.6 | 40.8 | 1.0x |

