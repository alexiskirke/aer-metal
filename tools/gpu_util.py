"""GPU utilisation (%) from IOAccelerator PerformanceStatistics, or -1 if unknown.

Benchmarks record it before each measurement: another GPU user (a game, a
video export) silently inflates our GPU times.
"""
import re
import subprocess


def gpu_util() -> int:
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return -1
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else -1


if __name__ == "__main__":
    print(gpu_util())
