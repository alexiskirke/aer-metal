#!/bin/sh
# M5 after-numbers: metal only, same circuits/method as M3 (bench_v1.py), 10-30 q.
# Waits for an idle GPU (<= 10 % utilisation) before every metal measurement because
# other GPU users inflate the timings, and refuses to run on battery (measured 5-13x
# slower end to end on battery + powermode 1, cause not established). Streams to logs/m5_bench.log; writes
# logs/m5_bench.done (exit code) when finished. Resumable (rows in the CSV are skipped).
cd "$(dirname "$0")/.." || exit 1
rm -f logs/m5_bench.done
.venv/bin/python -u bench/bench_v1.py --out bench/results_m5.csv --backends metal \
    --gpu-idle 10 --gpu-idle-timeout 900 --require-ac "$@" >> logs/m5_bench.log 2>&1
echo "exit=$?" > logs/m5_bench.done
