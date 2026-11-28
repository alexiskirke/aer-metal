"""aer-metal: Qiskit Aer's statevector simulator ported to Apple Metal.

GPU state is complex64 (Apple GPUs have no FP64).
"""
from . import _core
from ._core import device_info
from .statevector import MetalStateVector
from .circuit import apply_circuit, metal_state_array, metal_statevector


def __getattr__(name):
    # Lazy: importing the backend pulls in qiskit's transpiler/providers.
    if name == "MetalSimulator":
        from .backend import MetalSimulator
        return MetalSimulator
    raise AttributeError(name)


__all__ = ["MetalStateVector", "MetalSimulator", "apply_circuit", "metal_statevector", "metal_state_array",
           "device_info", "_core"]
__version__ = "0.1.0a1"
