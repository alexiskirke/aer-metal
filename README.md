# aer-metal

A GPU statevector simulator for Apple Silicon. It ports the GPU statevector path of
[Qiskit Aer](https://github.com/Qiskit/qiskit-aer) from CUDA/Thrust to Apple Metal and
provides it as a Qiskit `BackendV2`. Existing Qiskit code can switch to it by changing one line.

> **This is not an official Qiskit project.** It is an independent port and is not
> affiliated with or endorsed by IBM or the Qiskit project.

**Requirements:** macOS on Apple Silicon (arm64) and CPython 3.11–3.13. Intel Macs, Linux
and Windows are not supported.

## Precision: float32 only

Apple GPUs have no FP64. The state is stored as **complex64** (two float32 values per
amplitude), whereas Aer's default is complex128. Against Aer in double precision you can
expect:

- amplitude errors of about 1e-7 to 1e-6 (about 1e-6 relative at 30–33 qubits),
- state fidelity of about 1 − 1e-6,
- sampled counts that agree with Aer within shot noise.

If your work depends on amplitudes being accurate below about 1e-6, use Aer on the CPU.

## Install

```bash
pip install aer-metal              # arm64 wheel; needs an arm64 Python
```

To build from source (needs Xcode or the Command Line Tools; the Metal kernels are
compiled at runtime, so the offline Metal compiler is not required):

```bash
git clone https://github.com/alexiskirke/aer-metal && cd aer-metal
python -m venv .venv && .venv/bin/pip install ".[test]"
.venv/bin/python -m pytest -q tests
```

Make sure the Python itself is arm64 (`python -c "import platform; print(platform.machine())"`
must print `arm64`). An x86_64 Python running under Rosetta cannot load the module.

## One-line swap from AerSimulator

```python
from qiskit import QuantumCircuit, transpile
from aer_metal import MetalSimulator        # instead of: from qiskit_aer import AerSimulator

qc = QuantumCircuit(3)
qc.h(0); qc.cx(0, 1); qc.cx(1, 2)
qc.measure_all()

backend = MetalSimulator()                  # instead of: AerSimulator()
counts = backend.run(transpile(qc, backend), shots=4096, seed_simulator=1).result().get_counts()
print(counts)                               # {'000': ~2048, '111': ~2048}
```

You only need the statevector?

```python
from aer_metal import metal_statevector
sv = metal_statevector(qc.remove_final_measurements(inplace=False))  # qiskit.quantum_info.Statevector
```

It also works with the Qiskit primitives:
`BackendSamplerV2(backend=MetalSimulator())`, `BackendEstimatorV2(backend=MetalSimulator())`.

## What is supported

- Every gate that has a matrix (up to 10 qubits) or a definition. Native support for:
  all standard gates, `unitary`, `diagonal`, `mcx`/`mcphase` and other controlled gates
  (including `ctrl_state`), `initialize` and `state_preparation`. The last two load the
  vector directly, without synthesising gates.
- `shots`, `counts`, `memory=True`, `seed_simulator`, `parameter_binds`.
- Mid-circuit `measure`, `reset`, `if_test`/`if_else`, `while_loop`, `for_loop`, `switch`,
  `box`, classical `Var`s and `store`. These run per shot, with shot branching as in Aer.
  Circuits that only measure at the end are simulated once and then sampled.
- Aer's save instructions (run `import qiskit_aer` first so the `QuantumCircuit.save_*`
  methods exist): `save_statevector`, `save_state`, `save_statevector_dict`,
  `save_probabilities(_dict)`, `save_amplitudes(_squared)`,
  `save_expectation_value(_variance)`, `save_density_matrix`.
- Gate fusion ported from Aer (`fusion_enable`, `fusion_threshold`, `fusion_max_qubit`,
  `fusion_cost_factor`).
- Threadgroup-memory blocking (`blocking_enable=True` by default, `blocking_qubits=12`).
  Consecutive gates that act on the same 12 "local" qubits are applied in one pass over
  the state.
- Large states: one GPU buffer holds up to `device.maxBufferLength`. On a 128 GB machine
  that is 33 qubits (64 GiB).

**Not supported:** noise models (raises `NotImplementedError`), methods other than
`statevector`, `precision="double"`, and the legacy `c_if`. Aer tuning options this
backend does not know are ignored.

There is more in [docs/USAGE.md](docs/USAGE.md).

## Performance

Measured on an Apple M5 Max (40-core GPU, 18 CPU cores, 128 GB), on AC power. The table
shows wall time for `backend.run(qc, shots=1).result()`, which includes Python-side
lowering, fusion and blocking. Aer ran `AerSimulator(method="statevector")` on all CPU
cores with default fusion, from a **cold CPU**: the machine sat idle for 45 s before each
Aer run. Both were measured in the same session.

| circuit | qubits | aer-metal | Aer double | Aer single | speedup vs double |
|---|---|---|---|---|---|
| QFT | 16 | 3.6 ms | 9.8 ms | 6.2 ms | 2.7x |
| QFT | 20 | 8.1 ms | 29.5 ms | 33.3 ms | 3.6x |
| QFT | 24 | 21.4 ms | 0.43 s | 0.40 s | 20x |
| QFT | 26 | 74.6 ms | 2.12 s | 2.02 s | 28x |
| Quantum Volume | 16 | 14.8 ms | 17.7 ms | 18.2 ms | 1.2x |
| Quantum Volume | 20 | 22.5 ms | 75.0 ms | 62.9 ms | 3.3x |
| Quantum Volume | 24 | 68.4 ms | 1.27 s | 0.97 s | 19x |
| Quantum Volume | 26 | 0.21 s | 6.09 s | 5.85 s | 29x |
| random, depth 20 | 16 | 7.8 ms | 12.8 ms | 10.8 ms | 1.6x |
| random, depth 20 | 20 | 17.2 ms | 55.6 ms | 55.0 ms | 3.2x |
| random, depth 20 | 24 | 43.4 ms | 0.62 s | 0.62 s | 14x |
| random, depth 20 | 26 | 0.13 s | 3.08 s | 2.92 s | 23x |

![wall time vs qubits](https://raw.githubusercontent.com/alexiskirke/aer-metal/main/docs/bench_wall.png)

aer-metal is faster at every measured size from 14 qubits up. At 12 qubits Aer wins
on Quantum Volume (0.9x) and on random circuits (0.6x). At that size the fixed per-run
costs, a few milliseconds, are larger than the simulation work. At 30 qubits aer-metal takes 1.1 s (QFT), 3.5 s (Quantum Volume) and
1.6 s (random). The full tables are in [docs/REPORT.md](docs/REPORT.md) and
`bench/RESULTS_m5.md`.

**Thermal throttling caveat.** Under sustained load, Aer on the CPU slows down within
about a second and recovers after an idle period. In back-to-back runs on this laptop,
the same 24-qubit QFT took 0.9 s, then 1.9 s, 2.8 s and so on, up to 4.7 s. GPU timings
stayed stable. Long jobs therefore see larger speedups than the cold numbers above,
which are the fair comparison for short jobs. Power state matters too: on battery in
low-power mode, aer-metal ran 2–4x slower end to end (the cause was not established). Your numbers will depend on the
machine, its cooling and the power mode.

## How it works

- The state is a single `MTLBuffer` in shared (unified) memory, so there are no host–device
  copies.
- The Metal kernels mirror Aer's Thrust functors: dense 1–5-qubit matrices, diagonals,
  multi-controlled gates, permutations, reductions (norm, probabilities, Pauli expectation
  values), measurement collapse and sampling. They are compiled at runtime from the source
  embedded in the module.
- Many gates are encoded into a single command buffer, so the CPU does not make a round
  trip per gate.

## License

Apache-2.0. Parts of this project are ported from Qiskit Aer (Apache-2.0, © IBM). See
[NOTICE](NOTICE) and [LICENSE](LICENSE).
