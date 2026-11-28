#!/bin/sh
# Full M3 run; streams to logs/bench_v1.log, writes logs/bench_v1.done when finished.
cd "$(dirname "$0")/.." || exit 1
rm -f logs/bench_v1.done
.venv/bin/python -u bench/bench_v1.py --out bench/results_v1.csv "$@" >> logs/bench_v1.log 2>&1
echo "exit=$?" > logs/bench_v1.done
