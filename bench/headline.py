"""Print the headline Markdown table used in README.md and docs/REPORT.md.

aer-metal: results_m5.csv. Aer: results_m5_aer_cold.csv (fresh cold-CPU run, same
machine and power state). Usage: python bench/headline.py [--ns 16,20,24,26]
"""
from __future__ import annotations

import argparse
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"qft": "QFT", "qv": "Quantum Volume", "random": "random, depth 20"}


def load(name):
    out = {}
    for r in csv.DictReader(open(os.path.join(HERE, name))):
        if r.get("wall_s"):
            out[(r["family"], int(r["n"]), r["backend"])] = float(r["wall_s"])
    return out


def t(x):
    if x is None:
        return "–"
    if x >= 10:
        return f"{x:.0f} s"
    if x >= 1:
        return f"{x:.2f} s"
    if x >= 0.1:
        return f"{x:.2f} s"
    return f"{x * 1e3:.1f} ms"


def x(a, b):
    if a is None or b is None:
        return "–"
    r = a / b
    return f"{r:.1f}x" if r < 10 else f"{r:.0f}x"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="16,20,24,26")
    args = ap.parse_args()
    ns = [int(v) for v in args.ns.split(",")]
    m = load("results_m5.csv")
    a = load("results_m5_aer_cold.csv")
    print("| circuit | qubits | aer-metal | Aer double | Aer single | speedup vs double |")
    print("|---|---|---|---|---|---|")
    for fam in ("qft", "qv", "random"):
        for n in ns:
            w = m.get((fam, n, "metal"))
            d = a.get((fam, n, "aer_double"))
            s = a.get((fam, n, "aer_single"))
            print(f"| {NAMES[fam]} | {n} | {t(w)} | {t(d)} | {t(s)} | {x(d, w)} |")


if __name__ == "__main__":
    main()
