#!/bin/sh
# usage: tools/run_big.sh N [check ...]  (checks: ghz qft prod dyn; default all, one process each)
# -> logs/m4_big_N.log (streaming JSON lines + /usr/bin/time -l per check);
#    logs/m4_big_N.done holds the number of failed checks once everything finished.
cd "$(dirname "$0")/.." || exit 1
n=$1; shift
checks=${*:-"ghz qft prod dyn"}
rm -f logs/m4_big_$n.done
: > logs/m4_big_$n.log
fail=0
for c in $checks; do
  echo "== $c $(date '+%H:%M:%S') sysfree_pages=$(vm_stat | awk '/Pages free/ {print $3}')" >> logs/m4_big_$n.log
  /usr/bin/time -l .venv/bin/python -u -W ignore tools/big_check.py "$n" "$c" >> logs/m4_big_$n.log 2>&1 || fail=$((fail+1))
done
echo "$fail" > logs/m4_big_$n.done
exit $fail
