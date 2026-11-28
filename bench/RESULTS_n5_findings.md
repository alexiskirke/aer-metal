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
