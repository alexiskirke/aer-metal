#!/bin/sh
# Cold-CPU variant: 45 s idle before each Aer run, one rep. -> bench/results_v1_cold.csv
cd "$(dirname "$0")/.." || exit 1
rm -f logs/bench_v1_cold.done
.venv/bin/python -u bench/bench_v1.py --out bench/results_v1_cold.csv --ns 16,20,22,24,26 \
    --fid-max 0 --cooldown 45 "$@" >> logs/bench_v1_cold.log 2>&1
echo "exit=$?" > logs/bench_v1_cold.done
