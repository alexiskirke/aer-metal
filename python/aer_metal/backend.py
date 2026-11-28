"""MetalSimulator: a Qiskit BackendV2 running the aer-metal GPU statevector.

Usage mirrors AerSimulator::

    from aer_metal import MetalSimulator
    backend = MetalSimulator()
    result = backend.run(transpile(qc, backend), shots=1000).result()

Circuits do not *need* transpiling: any gate with a matrix or a definition is
executed (dense up to 10 qubits, else via its definition).
"""
from __future__ import annotations

import datetime
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from qiskit.circuit import (BoxOp, BreakLoopOp, ContinueLoopOp, ForLoopOp, IfElseOp,
                            Measure, Parameter, QuantumCircuit, Reset, SwitchCaseOp,
                            WhileLoopOp)
from qiskit.circuit.library import (DiagonalGate, Initialize, MCPhaseGate, MCXGate,
                                    StatePreparation, UnitaryGate,
                                    get_standard_gate_name_mapping)
from qiskit.providers import BackendV2, JobStatus, JobV1, Options
from qiskit.result import Result
from qiskit.transpiler import Target

from . import _core, __version__
from .executor import run_circuit
from .blocking import BlockConfig
from .fusion import FusionConfig
from .lowering import DM_INVALID_SAVES, Lowerer, circuit_channels, iter_operations
from .noise import compile_noise_model

_VARIADIC = {
    "unitary": UnitaryGate,
    "diagonal": DiagonalGate,
    "initialize": Initialize,
    "state_preparation": StatePreparation,
    "mcx": MCXGate,
    "mcphase": MCPhaseGate,
    "if_else": IfElseOp,
    "while_loop": WhileLoopOp,
    "for_loop": ForLoopOp,
    "switch_case": SwitchCaseOp,
    "box": BoxOp,
    "break_loop": BreakLoopOp,
    "continue_loop": ContinueLoopOp,
}

_GATE_VARIADIC = {"unitary", "diagonal", "mcx", "mcphase"}

_SAVE_CLASSES = [
    "SaveStatevector", "SaveStatevectorDict", "SaveState", "SaveProbabilities",
    "SaveProbabilitiesDict", "SaveAmplitudes", "SaveAmplitudesSquared",
    "SaveExpectationValue", "SaveExpectationValueVariance", "SaveDensityMatrix",
]


def _max_qubits() -> int:
    info = _core.device_info()
    limit = min(info["max_buffer_length"], info["recommended_max_working_set_size"])
    return int(math.floor(math.log2(limit / 8)))


_NON_GATES = {"measure", "reset", "barrier", "delay", "global_phase"}


def _build_target(num_qubits: int, basis_gates=None) -> Target:
    """``basis_gates`` (from a noise model): restrict the gates to them, as
    AerSimulator does (method gates & noise_model.basis_gates), so transpiling
    for the backend lands gates on the noisy names."""
    t = Target(description="aer-metal GPU statevector", num_qubits=num_qubits)
    skip = {"delay", "global_phase"} if basis_gates is None else {"global_phase"}
    basis = set(basis_gates) if basis_gates is not None else None
    for name, gate in get_standard_gate_name_mapping().items():
        if name in skip:
            continue
        if basis is not None and name not in _NON_GATES and name not in basis:
            continue
        t.add_instruction(gate, name=name)
    for name, cls in _VARIADIC.items():
        if basis is not None and name in _GATE_VARIADIC and name not in basis:
            continue
        t.add_instruction(cls, name=name)
    if basis is not None:
        try:
            from qiskit_aer.noise.errors.base_quantum_error import QuantumChannelInstruction

            t.add_instruction(QuantumChannelInstruction, name="quantum_channel")
        except ImportError:
            pass
    try:
        import qiskit_aer.library as L

        for cname in _SAVE_CLASSES:
            cls = getattr(L, cname, None)
            if cls is None:
                continue
            # instruction names as Aer emits them
            nm = {"SaveExpectationValue": "save_expval",
                  "SaveExpectationValueVariance": "save_expval_var",
                  "SaveAmplitudesSquared": "save_amplitudes_sq"}.get(cname)
            if nm is None:
                nm = "save_" + "".join("_" + c.lower() if c.isupper() else c
                                       for c in cname[4:]).lstrip("_")
            t.add_instruction(cls, name=nm)
    except ImportError:
        pass
    return t


class MetalJob(JobV1):
    def __init__(self, backend, job_id, fn):
        super().__init__(backend, job_id)
        self._fn = fn
        self._future = None

    def submit(self):
        if self._future is not None:
            raise RuntimeError("job already submitted")
        self._future = _EXECUTOR.submit(self._fn)

    def result(self, timeout=None) -> Result:
        return self._future.result(timeout=timeout)

    def status(self) -> JobStatus:
        if self._future is None:
            return JobStatus.INITIALIZING
        if self._future.running():
            return JobStatus.RUNNING
        if self._future.cancelled():
            return JobStatus.CANCELLED
        if self._future.done():
            return JobStatus.ERROR if self._future.exception() else JobStatus.DONE
        return JobStatus.QUEUED

    def cancel(self):
        return self._future.cancel() if self._future else False


# One worker: the GPU state lives in one device queue, run jobs serially.
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aer_metal")


METHODS = ("automatic", "statevector", "density_matrix")


class MetalSimulator(BackendV2):
    """GPU statevector / density matrix simulator on Apple Metal (complex64)."""

    def __init__(self, **options):
        super().__init__(name="aer_metal_simulator",
                         description="Qiskit Aer statevector simulator ported to Apple Metal",
                         backend_version=__version__)
        self._target = _build_target(_max_qubits())
        if options:
            self.set_options(**options)

    @property
    def target(self) -> Target:
        return self._target

    @property
    def max_circuits(self):
        return None

    @classmethod
    def _default_options(cls) -> Options:
        return Options(
            shots=1024,
            seed_simulator=None,
            memory=False,
            method="automatic",
            device="GPU",
            precision="single",
            fusion_enable=True,
            # None: per method, as Aer -- statevector 14, density_matrix 7
            fusion_threshold=None,
            # None: statevector 2 with blocking (measured best) else 5 (Aer);
            # density_matrix 2 (Aer)
            fusion_max_qubit=None,
            fusion_cost_factor=1.8,
            noise_model=None,
            parameter_binds=None,
            blocking_enable=True,
            blocking_qubits=12,
            shot_branching_enable=True,
            shot_branching_max_branches=4096,
            batched_shots_gpu=True,
            batched_shots_gpu_max_qubits=16,
            batched_shots_gpu_max_batch=None,  # None: from shots and a 512 MiB budget
        )

    def set_options(self, **fields):
        for k, v in fields.items():
            if k == "method" and v not in METHODS:
                raise ValueError(f"aer_metal supports method in {METHODS}, not {v!r}")
            if k == "precision" and v != "single":
                raise ValueError("aer_metal GPU precision is 'single' (Apple GPUs have no FP64)")
            if k == "blocking_qubits" and not 1 <= int(v) <= 12:
                raise ValueError("blocking_qubits must be in 1..12 (32 KiB threadgroup memory)")
            if k == "noise_model" and v is not None and not hasattr(v, "_default_quantum_errors"):
                raise TypeError("noise_model must be a qiskit_aer.noise.NoiseModel")
        super().set_options(**fields)
        if "noise_model" in fields:
            nm = fields["noise_model"]
            self._target = _build_target(
                _max_qubits(), None if nm is None or nm.is_ideal() else nm.basis_gates)

    def run(self, run_input, **options) -> MetalJob:
        circuits = [run_input] if isinstance(run_input, QuantumCircuit) else list(run_input)
        opts = {k: getattr(self.options, k) for k in self.options}
        for k, v in options.items():
            if k not in opts:
                # accept-and-ignore Aer tuning options (max_parallel_*, blocking_*, ...)
                continue
            opts[k] = v
        nm = opts.get("noise_model")
        if nm is not None and not hasattr(nm, "_default_quantum_errors"):
            raise TypeError("noise_model must be a qiskit_aer.noise.NoiseModel")
        if opts.get("method") not in METHODS:
            raise ValueError(f"aer_metal supports method in {METHODS}, not {opts.get('method')!r}")
        job_id = str(uuid.uuid4())
        job = MetalJob(self, job_id, lambda: self._execute(circuits, opts, job_id))
        job.submit()
        return job

    # ------------------------------------------------------------------
    def _execute(self, circuits, opts, job_id) -> Result:
        t0 = time.perf_counter()
        shots = int(opts["shots"]) if opts["shots"] is not None else 1024
        seed = opts["seed_simulator"]
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2**31 - 1))
        circuits = _bind(circuits, opts.get("parameter_binds"))
        nm = opts.get("noise_model")
        table = compile_noise_model(nm) if nm is not None else None
        if nm is not None:
            circuits = _noise_passes(circuits, nm)
        results = []
        for i, qc in enumerate(circuits):
            exp_seed = seed + i
            rng = np.random.default_rng(exp_seed)
            if qc.parameters:
                raise ValueError(f"circuit {qc.name} has unbound parameters "
                                 f"{sorted(p.name for p in qc.parameters)}")
            tl = time.perf_counter()
            method = opts["method"]
            if method == "automatic":
                method = _automatic_method(table, qc, shots)
            density = method == "density_matrix"
            if density:
                _check_density_matrix(qc)
            fusion, blocking = _configs(opts, density)
            noise_method = _noise_method(table, qc)
            if density and noise_method in ("kraus", "circuit"):
                noise_method = "superop"  # Aer: every error is one superoperator
            ops = Lowerer(qc.num_qubits, fusion, blocking, noise=table,
                          noise_method=noise_method, density=density).lower(qc)
            t_lower = time.perf_counter() - tl
            out = run_circuit(ops, qc.num_qubits, qc.num_clbits, shots, rng,
                              memory=bool(opts["memory"]),
                              shot_branching=bool(opts["shot_branching_enable"]),
                              max_branches=int(opts["shot_branching_max_branches"]),
                              batched=bool(opts["batched_shots_gpu"]),
                              batched_max_qubits=int(opts["batched_shots_gpu_max_qubits"]),
                              max_batch=opts["batched_shots_gpu_max_batch"],
                              density=density)
            out["metadata"]["time_taken_lowering"] = t_lower
            out["metadata"]["fusion"] = {"enabled": fusion.enable,
                                         "applied": fusion.enable and qc.num_qubits > fusion.threshold,
                                         "threshold": fusion.threshold,
                                         "max_fused_qubits": fusion.max_qubit}
            out["metadata"]["num_ops"] = len(ops)
            out["metadata"]["noise"] = noise_method
            data = dict(out["data"])
            if "counts" in out:
                data["counts"] = out["counts"]
            if "memory" in out:
                data["memory"] = out["memory"]
            results.append({
                "shots": shots,
                "success": True,
                "status": "DONE",
                "seed_simulator": exp_seed,
                "meas_level": 2,
                "header": _header(qc),
                "data": data,
                "metadata": out["metadata"],
                "time_taken": out["metadata"]["time_taken"],
            })
        return Result.from_dict({
            "backend_name": self.name,
            "backend_version": self.backend_version,
            "date": datetime.datetime.now().isoformat(),
            "job_id": job_id,
            "qobj_id": "",
            "success": True,
            "status": "COMPLETED",
            "results": results,
            "metadata": {"device": "GPU", "precision": "single",
                         "gpu": _core.device_info()["name"]},
            "time_taken": time.perf_counter() - t0,
        })


def _configs(opts, density: bool):
    """Fusion and cache-blocking settings; defaults per method as in Aer
    (statevector: threshold 14, max 5 -- 2 with blocking; density_matrix:
    threshold 7, max 2, superoperator fusion, no blocking)."""
    blocking = BlockConfig(enable=bool(opts["blocking_enable"]) and not density,
                           max_bits=int(opts["blocking_qubits"]))
    fmax, thr = opts["fusion_max_qubit"], opts["fusion_threshold"]
    if fmax is None:
        fmax = 2 if density or blocking.enable else 5
    if thr is None:
        thr = 7 if density else 14
    fusion = FusionConfig(enable=bool(opts["fusion_enable"]), threshold=int(thr),
                          max_qubit=int(fmax), cost_factor=float(opts["fusion_cost_factor"]),
                          superop=density)
    return fusion, blocking


def max_density_qubits() -> int:
    """Largest density matrix one GPU buffer holds (a 2n-qubit vector)."""
    return _max_qubits() // 2


def _density_valid(qc: QuantumCircuit) -> bool:
    """Aer validate_method(density_matrix): supported instructions + memory."""
    from .memory import gpu_free_bytes

    for op in iter_operations(qc):
        if op.name == "initialize" or op.name in DM_INVALID_SAVES:
            return False
    n = qc.num_qubits
    return n <= max_density_qubits() and (8 << (2 * n)) <= gpu_free_bytes()


def _check_density_matrix(qc: QuantumCircuit) -> None:
    for op in iter_operations(qc):
        if op.name in DM_INVALID_SAVES:
            raise ValueError(f"circuit {qc.name} contains {op.name}, which the "
                             "density_matrix method does not support (as in Qiskit Aer)")
    if qc.num_qubits > max_density_qubits():
        raise ValueError(f"density_matrix: {qc.num_qubits} qubits exceed the "
                         f"{max_density_qubits()}-qubit limit of one GPU buffer")


def _aer_can_sample(qc: QuantumCircuit) -> bool:
    """Aer Circuit::set_params can_sample (for the automatic method choice), with
    Aer's default truncation: ops that feed no later measurement / save
    (Circuit::check_result_ancestor) are dropped first. Then: no classical store,
    no initialize of a subset of qubits, and after the first measurement no
    conditional / control flow, no save, and no op on a measured qubit other
    than measure."""
    from qiskit.circuit import ControlFlowOp

    items = [(inst.operation, {qc.find_bit(q).index for q in inst.qubits})
             for inst in qc.data]
    if any(op.name == "store" for op, _ in items):
        return False
    # reverse pass: result ancestors (barriers / delays never are)
    anc_q: set = set()
    keep = [False] * len(items)
    for i in range(len(items) - 1, -1, -1):
        op, qs = items[i]
        if op.name in ("barrier", "delay"):
            continue
        if op.name == "measure" or op.name.startswith("save_") or qs & anc_q:
            anc_q |= qs
            keep[i] = True
    measured: set = set()
    seen = False
    for (op, qs), k in zip(items, keep):
        if not k:
            continue
        if op.name == "initialize" and len(qs) < qc.num_qubits:
            return False
        if op.name == "measure":
            seen = True
            measured |= qs
            continue
        if not seen:
            continue
        if isinstance(op, ControlFlowOp) or op.name.startswith("save_"):
            return False
        if qs & measured:
            return False
    return True


def _automatic_method(table, qc: QuantumCircuit, shots: int) -> str:
    """Aer Controller::automatic_simulation_method: the density matrix when the
    noise model has quantum errors, n < 30, shots > 2^n, the density matrix method
    can run the circuit and the circuit can be measure-sampled. (Aer would pick
    its stabilizer method for Clifford circuits; aer-metal uses the statevector.)"""
    n = qc.num_qubits
    noisy = (table is not None and table.has_quantum_errors) or bool(circuit_channels(qc))
    if (noisy and n < 30 and shots > (1 << n) and _density_valid(qc)
            and _aer_can_sample(qc)):
        return "density_matrix"
    return "statevector"


def _noise_method(table, qc: QuantumCircuit) -> str:
    """Aer CircuitExecutor::run_circuit_with_sampled_noise method choice:
    ideal / readout (no quantum errors) / kraus (the noise model holds a
    non-unitary Kraus error) / circuit (runtime sampling of error circuits)."""
    from .noise import compile_error

    chans = circuit_channels(qc)
    if (table is None or not table.has_quantum_errors) and not chans:
        return "ideal" if table is None or table.is_ideal else "readout"
    if (table is not None and table.has_kraus) or any(compile_error(c).has_kraus
                                                      for c in chans):
        return "kraus"
    return "circuit"


def _noise_passes(circuits, nm):
    """The noise model's custom passes (e.g. relaxation on delay), run only on
    circuits that contain a delay, as AerBackend._assemble_noise_model does."""
    npm = nm._pass_manager()
    if npm is None:
        return circuits
    out = []
    for qc in circuits:
        has_delay = any(op.name == "delay" for op in iter_operations(qc))
        out.append(npm.run(qc) if has_delay else qc)
    return out


def _header(qc: QuantumCircuit) -> dict:
    return {
        "name": qc.name,
        "n_qubits": qc.num_qubits,
        "memory_slots": qc.num_clbits,
        "creg_sizes": [[r.name, r.size] for r in qc.cregs],
        "qreg_sizes": [[r.name, r.size] for r in qc.qregs],
        "clbit_labels": [[r.name, j] for r in qc.cregs for j in range(r.size)],
        "global_phase": float(qc.global_phase) if not hasattr(qc.global_phase, "parameters")
        else 0.0,
        "metadata": dict(qc.metadata or {}),
    }


def _bind(circuits, parameter_binds):
    """Aer-style parameter_binds: one dict {param: [values...]} per circuit."""
    if not parameter_binds:
        return circuits
    if len(parameter_binds) != len(circuits):
        raise ValueError("parameter_binds must have one entry per circuit")
    out = []
    for qc, binds in zip(circuits, parameter_binds):
        if not binds:
            out.append(qc)
            continue
        nvals = {len(v) for v in binds.values()}
        if len(nvals) != 1:
            raise ValueError("all parameters in a bind dict need the same number of values")
        for j in range(nvals.pop()):
            out.append(qc.assign_parameters({p: v[j] for p, v in binds.items()}))
    return out
