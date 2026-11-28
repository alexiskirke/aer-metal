#!/bin/sh
# Fresh cold-CPU Aer sweep under the same conditions as the M5 metal run (AC power).
# 45 s idle before each single Aer run. M3's cold Aer rows turned out to be up to ~3x
# slower than a re-check on the same machine (QFT 26 q: 5.9 s then, 2.1 s now; the M3 run
# did not record the power state), so the M5 comparison uses these rows instead.
# Streams to logs/m5_aer_cold.log; writes logs/m5_aer_cold.done. Resumable.
cd "$(dirname "$0")/.." || exit 1
rm -f logs/m5_aer_cold.done
.venv/bin/python -u bench/bench_v1.py --out bench/results_m5_aer_cold.csv \
    --backends aer_double,aer_single --ns 12,14,16,17,18,19,20,22,24,26 \
    --fid-max 0 --cooldown 45 --require-ac "$@" >> logs/m5_aer_cold.log 2>&1
echo "exit=$?" > logs/m5_aer_cold.done
