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
from .lowering import Lowerer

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

_SAVE_CLASSES = [
    "SaveStatevector", "SaveStatevectorDict", "SaveState", "SaveProbabilities",
    "SaveProbabilitiesDict", "SaveAmplitudes", "SaveAmplitudesSquared",
    "SaveExpectationValue", "SaveExpectationValueVariance", "SaveDensityMatrix",
]


def _max_qubits() -> int:
    info = _core.device_info()
    limit = min(info["max_buffer_length"], info["recommended_max_working_set_size"])
    return int(math.floor(math.log2(limit / 8)))


def _build_target(num_qubits: int) -> Target:
    t = Target(description="aer-metal GPU statevector", num_qubits=num_qubits)
    skip = {"delay", "global_phase"}
    for name, gate in get_standard_gate_name_mapping().items():
        if name in skip:
            continue
        t.add_instruction(gate, name=name)
    for name, cls in _VARIADIC.items():
        t.add_instruction(cls, name=name)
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


class MetalSimulator(BackendV2):
    """GPU statevector simulator on Apple Metal (complex64)."""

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
            method="statevector",
            device="GPU",
            precision="single",
            fusion_enable=True,
            fusion_threshold=14,
            fusion_max_qubit=None,  # None: 2 with blocking (measured best), else 5 (Aer)
            fusion_cost_factor=1.8,
            noise_model=None,
            parameter_binds=None,
            blocking_enable=True,
            blocking_qubits=12,
            shot_branching_enable=True,
            shot_branching_max_branches=4096,
        )

    def set_options(self, **fields):
        for k, v in fields.items():
            if k == "method" and v not in ("statevector", "automatic"):
                raise ValueError("aer_metal supports only method='statevector'")
            if k == "precision" and v != "single":
                raise ValueError("aer_metal GPU precision is 'single' (Apple GPUs have no FP64)")
            if k == "blocking_qubits" and not 1 <= int(v) <= 12:
                raise ValueError("blocking_qubits must be in 1..12 (32 KiB threadgroup memory)")
            if k == "noise_model" and v is not None:
                raise NotImplementedError("noise models are not supported by aer_metal (v1)")
        super().set_options(**fields)

    def run(self, run_input, **options) -> MetalJob:
        circuits = [run_input] if isinstance(run_input, QuantumCircuit) else list(run_input)
        opts = {k: getattr(self.options, k) for k in self.options}
        for k, v in options.items():
            if k not in opts:
                # accept-and-ignore Aer tuning options (max_parallel_*, blocking_*, ...)
                continue
            opts[k] = v
        if opts.get("noise_model") is not None:
            raise NotImplementedError("noise models are not supported by aer_metal (v1)")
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
        blocking = BlockConfig(enable=bool(opts["blocking_enable"]),
                               max_bits=int(opts["blocking_qubits"]))
        fmax = opts["fusion_max_qubit"]
        if fmax is None:
            fmax = 2 if blocking.enable else 5
        fusion = FusionConfig(enable=bool(opts["fusion_enable"]),
                              threshold=int(opts["fusion_threshold"]),
                              max_qubit=int(fmax),
                              cost_factor=float(opts["fusion_cost_factor"]))
        circuits = _bind(circuits, opts.get("parameter_binds"))
        results = []
        for i, qc in enumerate(circuits):
            exp_seed = seed + i
            rng = np.random.default_rng(exp_seed)
            if qc.parameters:
                raise ValueError(f"circuit {qc.name} has unbound parameters "
                                 f"{sorted(p.name for p in qc.parameters)}")
            tl = time.perf_counter()
            ops = Lowerer(qc.num_qubits, fusion, blocking).lower(qc)
            t_lower = time.perf_counter() - tl
            out = run_circuit(ops, qc.num_qubits, qc.num_clbits, shots, rng,
                              memory=bool(opts["memory"]),
                              shot_branching=bool(opts["shot_branching_enable"]),
                              max_branches=int(opts["shot_branching_max_branches"]))
            out["metadata"]["time_taken_lowering"] = t_lower
            out["metadata"]["fusion"] = {"enabled": fusion.enable,
                                         "applied": fusion.enable and qc.num_qubits > fusion.threshold,
                                         "threshold": fusion.threshold,
                                         "max_fused_qubits": fusion.max_qubit}
            out["metadata"]["num_ops"] = len(ops)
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
