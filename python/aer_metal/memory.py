"""Memory budgeting for large states (unified memory: GPU states and host copies
share the same physical RAM).

All checks use what Metal reports as allocated right now, so they account for
every live state, not just the one being worked on.
"""
from __future__ import annotations

import ctypes
import ctypes.util

from . import _core

HOST_FRACTION = 0.85   # of physical RAM usable by GPU states + host copies


def physical_memory() -> int:
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    v = ctypes.c_uint64(0)
    sz = ctypes.c_size_t(8)
    if libc.sysctlbyname(b"hw.memsize", ctypes.byref(v), ctypes.byref(sz), None, 0) != 0:
        raise OSError("sysctlbyname(hw.memsize) failed")
    return int(v.value)


def state_bytes(num_qubits: int, itemsize: int = 8) -> int:
    return itemsize << num_qubits


def gpu_free_bytes() -> int:
    """Bytes a new GPU state may still use (Metal's recommended working set)."""
    ws = _core.device_info()["recommended_max_working_set_size"]
    return max(0, int(ws) - int(_core.allocated_bytes()))


def host_free_bytes() -> int:
    """Bytes a host-side copy may still use (physical RAM minus GPU allocations)."""
    return max(0, int(HOST_FRACTION * physical_memory()) - int(_core.allocated_bytes()))


def gpu_states_that_fit(num_qubits: int) -> int:
    return gpu_free_bytes() // state_bytes(num_qubits)


def require_host(nbytes: int, what: str, hint: str = "") -> None:
    free = host_free_bytes()
    if nbytes > free:
        msg = (f"aer_metal: {what} needs {nbytes / 2**30:.1f} GiB of host memory but only "
               f"{free / 2**30:.1f} GiB is available (GPU states hold "
               f"{_core.allocated_bytes() / 2**30:.1f} GiB of "
               f"{physical_memory() / 2**30:.0f} GiB RAM).")
        raise MemoryError(msg + (" " + hint if hint else ""))


def require_gpu(nbytes: int, what: str) -> None:
    free = gpu_free_bytes()
    if nbytes > free:
        raise MemoryError(
            f"aer_metal: {what} needs {nbytes / 2**30:.1f} GiB on the GPU but only "
            f"{free / 2**30:.1f} GiB of the recommended working set is free.")
