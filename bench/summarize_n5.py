"""Summarize bench/results_n5.csv into markdown (stdout).

Usage: .venv/bin/python bench/summarize_n5.py [bench/results_n5.csv] [--after bench/results_n5_b.csv]
       > bench/RESULTS_n5.md

--after: a later re-run of some cells (same grid keys). Its valid ok rows replace the
matching cells in the main tables (marked with *), and a before/after table is printed.
--changed-at TS: time of the code change the re-run measures; a "before" row timestamped
at or after TS was already measured with the new code and is not used as a before value.

A row counts as valid only if status == ok, power starts with "ac" and gpu_util_max <= 10
(for Aer rows the GPU reading is informational). Invalid ok-rows are shown in brackets and
excluded from every comparison.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

BACKENDS = ["metal_batched", "metal_branching", "metal_dm",
            "aer_sv_double", "aer_sv_single", "aer_dm_double", "aer_dm_single"]
METAL = BACKENDS[:3]
AER = BACKENDS[3:]


def valid(r: dict) -> bool:
    if r["status"] != "ok" or not r["power"].startswith("ac"):
        return False
    if r["backend"].startswith("metal"):
        try:
            return float(r["gpu_util_max"] or 0) <= 10
        except ValueError:
            return False
    return True


def fmt(t: float) -> str:
    return f"{t:.3f}" if t < 10 else f"{t:.1f}"


def aer_auto(n: int, shots: int) -> str:
    # Aer's automatic rule for these circuits (noisy, n < 30, density-matrix valid):
    return "aer_dm_double" if shots > (1 << n) else "aer_sv_double"


def main():
    argv = sys.argv[1:]
    after_path = None
    if "--after" in argv:
        i = argv.index("--after")
        after_path = argv[i + 1]
        del argv[i:i + 2]
    changed_at = None
    if "--changed-at" in argv:
        i = argv.index("--changed-at")
        changed_at = argv[i + 1]
        del argv[i:i + 2]
    path = argv[0] if argv else "bench/results_n5.csv"
    rows = list(csv.DictReader(open(path)))
    key = lambda r: (r["family"], r["noise"], int(r["shots"]), int(r["n"]), r["backend"])
    cell = {}
    for r in rows:
        cell[key(r)] = r
    before, replaced = {}, set()
    after_rows = list(csv.DictReader(open(after_path))) if after_path else []
    for r in after_rows:
        k = key(r)
        if k in cell:
            before[k] = cell[k]
        if valid(r) or k not in cell:
            cell[k] = r
            replaced.add(k)
    series = sorted({(r["family"], r["noise"], int(r["shots"])) for r in rows},
                    key=lambda k: (["layered", "qv", "qft"].index(k[0]) if k[0] in
                                   ("layered", "qv", "qft") else 9, k[1] != "light", k[2]))
    ts = sorted(r["timestamp"] for r in rows if r.get("timestamp"))
    nvalid = sum(valid(r) for r in rows)
    bad = [r for r in rows if r["status"] == "ok" and not valid(r)]
    print("# N5 noisy-simulation benchmark: aer-metal vs Qiskit Aer\n")
    import os
    findings = os.path.join(os.path.dirname(os.path.abspath(__file__)), "RESULTS_n5_findings.md")
    if os.path.exists(findings):   # hand-written findings, kept at the top
        print(open(findings).read().rstrip() + "\n")
        print("## Data\n")
    print(f"Source `{path}` ({len(rows)} rows, {nvalid} valid ok rows, {len(bad)} invalid ok rows; "
          f"run {ts[0] if ts else '?'} .. {ts[-1] if ts else '?'}). Script `bench/bench_n5.py` "
          "(protocol in its docstring). Wall time of `run(...).result()` in seconds, best of up "
          "to 3 back-to-back runs (one run if >= 2 s). `-` = skipped (over the per-series budget "
          "or density matrix > 16 q); `[x]` = measured but invalid (GPU busy or not on AC).\n")
    if after_path:
        ats = sorted(r["timestamp"] for r in after_rows if r.get("timestamp"))
        print(f"Cells marked `*` come from the later re-run `{after_path}` ({len(after_rows)} rows, "
              f"run {ats[0] if ats else '?'} .. {ats[-1] if ats else '?'}) and replace the "
              "original measurement; the before/after table is at the end.\n")
    print("Speed-up columns (Aer time / metal time, > 1 = metal faster): best metal method vs best Aer method (any precision), and "
          "metal automatic-equivalent / Aer automatic (Aer's rule: density matrix when "
          "shots > 2^n, else statevector trajectories; metal's own `automatic` applies the same "
          "rule).\n")
    dm_wins_against_rule = []
    for fam, noise, shots in series:
        ns = sorted({int(r["n"]) for r in rows if (r["family"], r["noise"], int(r["shots"]))
                     == (fam, noise, shots)})
        print(f"## {fam} / {noise} / {shots} shots\n")
        print("| n | " + " | ".join(BACKENDS) + " | best metal / best Aer | auto vs auto |")
        print("|---" * (len(BACKENDS) + 3) + "|")
        for n in ns:
            vals, cols = {}, []
            for b in BACKENDS:
                r = cell.get((fam, noise, shots, n, b))
                if r is None:
                    cols.append("")
                elif r["status"] != "ok":
                    cols.append("-" + ("*" if (fam, noise, shots, n, b) in replaced else ""))
                elif not valid(r):
                    cols.append(f"[{fmt(float(r['wall_s']))}]")
                else:
                    vals[b] = float(r["wall_s"])
                    star = "*" if (fam, noise, shots, n, b) in replaced else ""
                    cols.append(fmt(vals[b]) + star)
            bm = min((vals[b], b) for b in METAL if b in vals) if any(b in vals for b in METAL) else None
            ba = min((vals[b], b) for b in AER if b in vals) if any(b in vals for b in AER) else None
            sp = f"{ba[0] / bm[0]:.1f}x ({bm[1][6:]} vs {ba[1][4:]})" if bm and ba else ""
            ma = "metal_dm" if shots > (1 << n) else "metal_batched"
            aa = aer_auto(n, shots)
            au = f"{vals[aa] / vals[ma]:.1f}x" if ma in vals and aa in vals else ""
            print(f"| {n} | " + " | ".join(cols) + f" | {sp} | {au} |")
            if (shots <= (1 << n) and "metal_dm" in vals and "metal_batched" in vals
                    and vals["metal_dm"] < vals["metal_batched"]):
                dm_wins_against_rule.append((fam, noise, shots, n, vals["metal_batched"] / vals["metal_dm"]))
        print()
    print("## Where the GPU density matrix beats GPU trajectories although Aer's rule picks trajectories\n")
    if dm_wins_against_rule:
        print("| family | noise | shots | n | trajectories / density matrix |")
        print("|---|---|---|---|---|")
        for fam, noise, shots, n, x in dm_wins_against_rule:
            print(f"| {fam} | {noise} | {shots} | {n} | {x:.1f}x |")
    else:
        print("None.")
    print()
    if after_path:
        print("## Before / after the re-run\n")
        print("Wall seconds; `-` = skipped. speed-up = before / after."
              + (f" Code change at {changed_at}." if changed_at else "") + "\n")
        print("| family | noise | shots | n | backend | before | after | speed-up |")
        print("|---|---|---|---|---|---|---|---|")
        order = {f: i for i, f in enumerate(["layered", "qv", "qft"])}
        for k in sorted(replaced, key=lambda k: (order.get(k[0], 9), k[1], k[2], k[4], k[3])):
            a, b0 = cell[k], before.get(k)
            if b0 is None:
                continue
            ta = float(a["wall_s"]) if valid(a) else None
            tb = float(b0["wall_s"]) if valid(b0) else None
            if ta is None and tb is None:
                continue
            late = bool(changed_at and b0.get("timestamp", "") >= changed_at and tb is not None)
            sp = f"{tb / ta:.1f}x" if ta and tb and not late else ""
            tbs = "-" if tb is None else (f"n/a ({fmt(tb)} measured {b0['timestamp'][11:16]}, after the change)"
                                          if late else fmt(tb))
            print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | "
                  f"{tbs} | {fmt(ta) if ta is not None else '-'} | {sp} |")
        print()
    if bad:
        print("## Invalid rows (excluded)\n")
        for r in bad:
            print(f"- {r['family']} {r['n']} q {r['noise']} {r['shots']} {r['backend']}: "
                  f"gpu_util_max={r['gpu_util_max']} power={r['power']} at {r['timestamp']}")


if __name__ == "__main__":
    main()
