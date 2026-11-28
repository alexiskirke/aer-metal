"""Summarise bench/results_v1.csv as markdown tables + GPU/CPU crossover.

  .venv/bin/python bench/summarize_v1.py [bench/results_v1.csv] > bench/RESULTS_v1.md
"""
import csv
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "bench/results_v1.csv"
rows = list(csv.DictReader(open(path)))
data = defaultdict(dict)  # (family) -> n -> backend -> row
for r in rows:
    data[r["family"]].setdefault(int(r["n"]), {})[r["backend"]] = r


def f(x, fmt="{:.4f}"):
    return fmt.format(float(x)) if x not in ("", None) else "–"


print("# Benchmark v1 results\n")
print("Wall time of `backend.run(qc, shots=1).result()` (median of up to 5 reps), "
      "circuit transpiled to u/cx/cp, final `save_probabilities([0])`. "
      "Aer = AerSimulator(method='statevector'), all CPU cores, default fusion. "
      "metal sim = GPU execution only; metal lower = Python lowering + fusion.\n")
for fam in data:
    print(f"## {fam}\n")
    print("| n | ops | metal wall s | metal sim s | metal lower s | aer double s | aer single s "
          "| speedup vs double (wall) | speedup vs single (wall) | metal fidelity |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    cross_d = cross_s = None
    for n in sorted(data[fam]):
        b = data[fam][n]
        m, d, s = b.get("metal", {}), b.get("aer_double", {}), b.get("aer_single", {})
        mw = float(m["wall_s"]) if m.get("wall_s") else None
        dw = float(d["wall_s"]) if d.get("wall_s") else None
        sw = float(s["wall_s"]) if s.get("wall_s") else None
        spd = f"{dw / mw:.1f}x" if mw and dw else "–"
        sps = f"{sw / mw:.1f}x" if mw and sw else "–"
        # crossover = smallest n from which metal wins at every larger measured n
        if mw and dw:
            cross_d = (cross_d or n) if dw > mw else None
        if mw and sw:
            cross_s = (cross_s or n) if sw > mw else None
        ops = m.get("num_ops_in") or d.get("num_ops_in", "")
        print(f"| {n} | {ops} | {f(m.get('wall_s'))} | {f(m.get('sim_s'))} | "
              f"{f(m.get('lower_s'))} | {f(d.get('wall_s'))} | {f(s.get('wall_s'))} | "
              f"{spd} | {sps} | {m.get('fidelity', '') or '–'} |")
    print(f"\nMetal (wall) beats Aer at every measured n >= {cross_d} (vs double), >= {cross_s} (vs single)\n")
