"""Plot docs/bench_wall.png: end-to-end wall time vs qubits, one panel per circuit.

Series: aer-metal (results_m5.csv) and Aer double / single precision on a cold CPU
(results_m5_aer_cold.csv, 12-26 q), measured in the same session. Needs matplotlib
(`pip install matplotlib`; not a package dependency).
"""
from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "bench_wall.png")

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
SERIES = [  # (label, csv, backend, colour, linestyle); all measured the same evening, AC power
    ("aer-metal (GPU, float32)", "results_m5.csv", "metal", "#257de0", "-"),
    ("Aer double, cold CPU", "results_m5_aer_cold.csv", "aer_double", "#f47230", "-"),
    ("Aer single, cold CPU", "results_m5_aer_cold.csv", "aer_single", "#00b894", "--"),
]
TITLES = {"qft": "QFT", "qv": "Quantum Volume", "random": "Random, depth 20"}


def load(name, backend):
    out = {}
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path)):
        if r["backend"] == backend and r.get("wall_s"):
            out.setdefault(r["family"], {})[int(r["n"])] = float(r["wall_s"])
    return out


def main():
    data = [(lab, load(f, b), c, ls) for lab, f, b, c, ls in SERIES]
    fams = ["qft", "qv", "random"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, fam in zip(axes, fams):
        for lab, d, c, ls in data:
            pts = sorted(d.get(fam, {}).items())
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=c, ls=ls, lw=2, marker="o", ms=4, label=lab,
                    solid_capstyle="round")
            # direct label at the last point (text in text ink, not series colour)
            if "single" in lab:
                continue  # sits on top of Aer double; the legend identifies it
            ax.annotate(f"{ys[-1]:.2g} s", (xs[-1], ys[-1]), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT2)
        ax.set_yscale("log")
        ax.set_title(TITLES[fam], color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("qubits", color=TEXT2)
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=9)
        ax.set_xlim(right=ax.get_xlim()[1] + 1.5)
    axes[0].set_ylabel("wall time per run, seconds (log)", color=TEXT2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=9, labelcolor=TEXT, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT, dpi=150, facecolor="white")
    print(os.path.abspath(OUT))


if __name__ == "__main__":
    main()
