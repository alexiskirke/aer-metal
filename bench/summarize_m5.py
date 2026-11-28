"""Write bench/RESULTS_m5.md: M5 metal numbers vs M3 metal and vs M3 Aer.

Inputs: results_m5.csv (M5, metal only), results_v1.csv (M3 sustained),
results_v1_cold.csv (M3 cold-CPU Aer). Aer's code did not change between M3
and M5, so its M3 rows are reused.
"""
from __future__ import annotations

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    path = os.path.join(HERE, name)
    out = {}
    if not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path)):
        if r.get("wall_s"):
            out[(r["family"], int(r["n"]), r["backend"])] = r
    return out


def f(r, key):
    try:
        return float(r[key])
    except (KeyError, TypeError, ValueError):
        return None


def fmt_t(x):
    if x is None:
        return "–"
    if x >= 10:
        return f"{x:.0f} s"
    if x >= 1:
        return f"{x:.2f} s"
    return f"{x * 1e3:.1f} ms" if x < 0.1 else f"{x:.3f} s"


def fmt_x(a, b):
    if a is None or b is None or b == 0:
        return "–"
    r = a / b
    return f"{r:.1f}x" if r < 100 else f"{r:.0f}x"


def main():
    m5 = load("results_m5.csv")
    v1 = load("results_v1.csv")
    cold = load("results_v1_cold.csv")
    fresh = load("results_m5_aer_cold.csv")
    lines = ["# M5 performance results — aer-metal after tuning", "",
             "Same circuits and method as M3 (`bench_v1.py`; see `README.md`), same machine,",
             "AC power. **Aer cold** = a fresh cold-CPU Aer run taken right after the metal run",
             "(`run_m5_aer_cold.sh`: 45 s idle before each single Aer run, the best case for",
             "Aer), 12–26 q. Every metal row was measured with the GPU idle (`gpu_util` <= 10 %).",
             "Six Aer rows (random 20–26 q) first ran while another application was using the",
             "GPU; they were discarded and measured again with the machine idle.",
             "",
             "**Why Aer was re-run.** M3's cold Aer rows were 2.6–3.3x slower than a re-check",
             "on the same machine (QFT 26 q: 5.92 s in M3, 2.12 s now; QV 26 q: 16.8 vs 6.1 s;",
             "random 26 q: 10.1 vs 3.1 s). The M3 run did not record the power state, so the",
             "cause is not established. Speedups against the M3 Aer numbers would be overstated,",
             "so this table uses only fresh Aer rows. The *M3 metal* column is M3's cold run",
             "(sustained run where cold is missing), for the before/after of the metal code.",
             "It may carry the same unknown slowdown, mostly in its CPU-side lowering, so",
             "*gain* is an upper bound. The clean measure of the code change is the same-run",
             "A/B in `m5/blocking_26q.txt` and `tools/bench_blocking.py`: GPU time at 26 q,",
             "unblocked vs blocked, QFT 265 -> 42 ms, QV 401 -> 144 ms, random 231 -> 93 ms.", "",
             "What changed in M5: threadgroup-memory blocking (one memory pass applies",
             "every gate whose targets lie in 12 local qubits), a phase-sum record for runs",
             "of diagonal gates, 2-qubit fusion before blocking, a faster mat5 kernel,",
             "~3–4x faster Python fusion, and GPU chunk sums for sampling.", ""]
    fams = sorted({k[0] for k in m5})
    for fam in fams:
        lines += [f"## {fam}", "",
                  "| n | M3 metal wall | M5 metal wall | gain | M5 GPU (sim) | M5 lowering "
                  "| Aer double cold | speedup | Aer single cold | speedup | fidelity |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in sorted({k[1] for k in m5 if k[0] == fam}):
            r = m5[(fam, n, "metal")]
            w5 = f(r, "wall_s")
            old = cold.get((fam, n, "metal")) or v1.get((fam, n, "metal"))
            w3 = f(old, "wall_s") if old else None
            ad = fresh.get((fam, n, "aer_double"))
            as_ = fresh.get((fam, n, "aer_single"))
            wad = f(ad, "wall_s") if ad else None
            was = f(as_, "wall_s") if as_ else None
            fid = r.get("fidelity") or "–"
            if fid not in ("–", "skipped"):
                fid = f"{float(fid):.7f}"
            lines.append(
                f"| {n} | {fmt_t(w3)} | {fmt_t(w5)} | {fmt_x(w3, w5)} | {fmt_t(f(r, 'sim_s'))} "
                f"| {fmt_t(f(r, 'lower_s'))} | {fmt_t(wad)} | {fmt_x(wad, w5)} | {fmt_t(was)} "
                f"| {fmt_x(was, w5)} | {fid} |")
        lines.append("")
    utils = [int(r["gpu_util"]) for r in m5.values() if r.get("gpu_util") not in (None, "")]
    if utils:
        lines += [f"GPU utilisation recorded at the metal measurements: max {max(utils)} %.", ""]
    lines += ["Above 26 q there are no fresh Aer rows. M3's sustained-load Aer double took",
              "297 s (QFT), 754 s (QV) and 296 s (random) at 30 q; given the re-check above,",
              "treat those as upper bounds, not as the reference.", ""]
    out = os.path.join(HERE, "RESULTS_m5.md")
    with open(out, "w") as fh:
        fh.write("\n".join(lines))
    print(out)


if __name__ == "__main__":
    main()
