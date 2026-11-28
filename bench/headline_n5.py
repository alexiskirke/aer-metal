"""Headline tables for the noise benchmark (docs/REPORT.md section 9, README).

Usage: .venv/bin/python bench/headline_n5.py

Reads bench/results_n5.csv with the later re-run bench/results_n5_b.csv applied on top
(same rule as summarize_n5.py --after: a valid re-run row replaces the original cell).
"Automatic" = Aer's rule, applied to both: density matrix when shots > 2^n, else
statevector trajectories (metal_batched / aer_sv_double).
"""
from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_n5 import valid  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILIES = ["layered", "qv", "qft"]
SERIES = [("light", 1000), ("light", 10000), ("heavy", 1000), ("heavy", 10000)]
NS = [6, 8, 10, 12, 14, 16, 18, 20]


def load():
    key = lambda r: (r["family"], r["noise"], int(r["shots"]), int(r["n"]), r["backend"])
    cell = {}
    for r in csv.DictReader(open(os.path.join(HERE, "results_n5.csv"))):
        cell[key(r)] = r
    b = os.path.join(HERE, "results_n5_b.csv")
    if os.path.exists(b):
        for r in csv.DictReader(open(b)):
            if valid(r) or key(r) not in cell:
                cell[key(r)] = r
    return {k: float(r["wall_s"]) for k, r in cell.items() if valid(r)}


def t(s: float) -> str:
    return f"{s * 1e3:.0f} ms" if s < 1 else f"{s:.1f} s"


def main():
    v = load()

    def auto(fam, noise, shots, n):
        dm = shots > (1 << n)
        m = v.get((fam, noise, shots, n, "metal_dm" if dm else "metal_batched"))
        a = v.get((fam, noise, shots, n, "aer_dm_double" if dm else "aer_sv_double"))
        return m, a

    print("Speed-up of aer-metal over Aer, both on the automatic method (Aer time / "
          "aer-metal time; > 1 = aer-metal faster), lowest to highest over the three circuit "
          "families. Empty: not measured, because one of the runs was predicted to take over "
          "120 s.\n")
    print("| qubits | " + " | ".join(f"{no}, {sh} shots" for no, sh in SERIES) + " |")
    print("|---" * (len(SERIES) + 1) + "|")
    for n in NS:
        cols = []
        for no, sh in SERIES:
            xs = [a / m for fam in FAMILIES for m, a in [auto(fam, no, sh, n)] if m and a]
            cols.append("" if not xs else (f"{min(xs):.1f}x" if len(xs) == 1 or
                        f"{min(xs):.1f}" == f"{max(xs):.1f}" else f"{min(xs):.1f}-{max(xs):.1f}x"))
        print(f"| {n} | " + " | ".join(cols) + " |")
    print()
    print("Quantum Volume (depth 5), wall time of `run(...).result()`:\n")
    print("| qubits | noise | shots | method chosen | aer-metal | Aer double | speed-up |")
    print("|---|---|---|---|---|---|---|")
    for no, sh in SERIES:
        for n in (8, 12, 16):
            m, a = auto("qv", no, sh, n)
            if not (m and a):
                continue
            meth = "density matrix" if sh > (1 << n) else "trajectories"
            print(f"| {n} | {no} | {sh} | {meth} | {t(m)} | {t(a)} | {a / m:.1f}x |")


if __name__ == "__main__":
    main()
