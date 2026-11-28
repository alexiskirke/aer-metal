#!/bin/sh
# M4: metal-only benchmark at 31-33 q, one process per (family, n) so a big
# state never overlaps the previous one; waits for lazily freed memory first.
# -> bench/results_m4_large.csv, logs/bench_m4_large.log, logs/bench_m4_large.done
# (override with OUT=... TAG=... BENCH_ARGS=..., e.g. OUT=bench/results_m5_large.csv TAG=bench_m5_large)
cd "$(dirname "$0")/.." || exit 1
OUT=${OUT:-bench/results_m4_large.csv}; TAG=${TAG:-bench_m4_large}
rm -f logs/$TAG.done
fail=0
for n in ${NS:-31 32 33}; do
  for fam in qft qv random; do
    .venv/bin/python -c "
import sys, time; sys.path.insert(0, 'tools'); import big_check as b
need = (8 << $n) / 2**30 + b.MARGIN_GIB; t0 = time.time()
while b.reclaimable_gib() < need and time.time() - t0 < 120: time.sleep(3)
print(f'# preflight n=$n reclaimable {b.reclaimable_gib():.1f} GiB need {need:.1f}', flush=True)
sys.exit(0 if b.reclaimable_gib() >= need else 1)" >> logs/$TAG.log 2>&1 || { fail=$((fail+1)); continue; }
    /usr/bin/time -l .venv/bin/python -u -W ignore bench/bench_v1.py --out "$OUT" \
        --families $fam --ns $n --backends metal --fid-max 0 --target-s 0 ${BENCH_ARGS:-} \
        >> logs/$TAG.log 2>&1 || fail=$((fail+1))
  done
done
echo "failed=$fail" > logs/$TAG.done
