"""Write bench/RESULTS_m4_large.md from bench/results_m4_large.csv + logs/bench_m4_large.log
(peak memory footprint per process from /usr/bin/time -l), with the M3 30 q rows
(bench/results_v1.csv, sustained-load regime) for context."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def peaks():
    """(family, n) -> peak footprint GiB, from the per-process /usr/bin/time output."""
    out, cur = {}, None
    for line in (ROOT / "logs/bench_m4_large.log").read_text().splitlines():
        m = re.match(r"^(qft|qv|random)\s+(\d+)\s+metal\s", line)
        if m:
            cur = (m.group(1), int(m.group(2)))
        m = re.match(r"^\s*(\d+)\s+peak memory footprint", line)
        if m and cur:
            out[cur] = int(m.group(1)) / 2**30
            cur = None
    return out


def main():
    big = rows(ROOT / "bench/results_m4_large.csv")
    v1 = {(r["family"], int(r["n"]), r["backend"]): r for r in rows(ROOT / "bench/results_v1.csv")}
    pk = peaks()
    L = ["# M4 results: large states on one GPU (metal only)", "",
         "Apple M5 Max (40-core GPU, 128 GB unified memory), complex64 state in ONE MTLBuffer",
         "(maxBufferLength 80.6 GiB, so no chunking). One process per row, 1 rep, circuits as in",
         "bench_v1 (QFT on H|0>, QuantumVolume depth n, random depth 20; transpiled to the",
         "bench basis). `bench/run_m4_large.sh`; raw: `bench/results_m4_large.csv`.", "",
         "| family | n | state GiB | wall s | GPU sim s | lowering s | ops in -> fused | peak footprint GiB |",
         "|---|---|---|---|---|---|---|---|"]
    fams = ["qft", "qv", "random"]
    for fam in fams:
        r30 = v1.get((fam, 30, "metal"))
        if r30:
            L.append(f"| {fam} | 30 (M3) | 8 | {float(r30['wall_s']):.2f} | {float(r30['sim_s']):.2f} | "
                     f"{float(r30['lower_s']):.2f} | {r30['num_ops_in']} -> {r30['num_ops_backend']} | - |")
        for r in sorted((r for r in big if r["family"] == fam), key=lambda r: int(r["n"])):
            n = int(r["n"])
            p = pk.get((fam, n))
            L.append(f"| {fam} | {n} | {8 * 2 ** n / 2 ** 30:.0f} | {float(r['wall_s']):.2f} | "
                     f"{float(r['sim_s']):.2f} | {float(r['lower_s']):.2f} | "
                     f"{r['num_ops_in']} -> {r['num_ops_backend']} | "
                     f"{'%.1f' % p if p else '?'} |")
    L += ["", "Aer CPU at 30 q for comparison (M3, sustained-load regime, all cores):"]
    for fam in fams:
        a = v1.get((fam, 30, "aer_double"))
        m = v1.get((fam, 30, "metal"))
        if a and m:
            L.append(f"- {fam}: Aer double {float(a['wall_s']):.0f} s vs metal {float(m['wall_s']):.1f} s "
                     f"({float(a['wall_s']) / float(m['wall_s']):.0f}x)")
    L += ["", "Notes: time roughly doubles per added qubit (memory-bandwidth bound: every gate",
          "streams the whole state). `random` uses a different random circuit per n (seed 4321+n),",
          "so its rows are not a scaling series (random 33 has only 917 ops -> 50 fused). The 30 q",
          "rows come from the long-running M3 process; 31-33 q are fresh processes (first touch of",
          "the buffer included)."]
    L += ["", "## Correctness at 31-33 q (analytic references, `tools/big_check.py`)", "",
          "Run through MetalSimulator (transpile + fusion + GPU); one process per check.", "",
          "| n | check | ok | wall s | error | peak RSS GiB | notes |", "|---|---|---|---|---|---|---|"]
    import json
    for n in (31, 32, 33):
        f = ROOT / f"logs/m4_big_{n}.log"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            if d["check"] not in ("ghz", "qft", "prod", "dyn"):
                continue
            err = d.get("rel_amp_err", d.get("amp_err"))
            note = ""
            if d["check"] == "dyn":
                note = ("prefix re-simulated per shot" if d.get("prefix_copy") is False
                        else "per-shot from GPU copy of prefix")
                note += f", {d['shots']} shots"
            if d["check"] == "ghz":
                note = "2000 shots sampled by host scan"
            L.append(f"| {n} | {d['check']} | {d['ok']} | {d['wall_s']} | "
                     f"{'%.1e' % err if err is not None else '-'} | {d['peak_rss_gib']} | {note} |")
    L += ["", "error = max |amp - exact| relative to the amplitude scale (qft/prod) or absolute",
          "(ghz). Peak RSS counts only CPU-touched pages; the GPU-only checks keep it near 0",
          "while the process footprint is the full state (see table above)."]
    L += ["", "Aer double at 31 q was not run (16 GiB state x2 = 32 GiB would fit, but the",
          "30 q runs already took 5-13 min each and 31 q roughly doubles that).", ""]
    (ROOT / "bench/RESULTS_m4_large.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
