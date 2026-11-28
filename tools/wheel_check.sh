#!/bin/sh
# Install a built distribution into a FRESH venv outside the repo and run the
# test suite + the README example against the installed package.
#   tools/wheel_check.sh <python> <dist file (wheel or sdist)> <label>
# Output streams to logs/wheel_check_<label>.log; logs/wheel_check_<label>.done
# holds the exit code.
set -u
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd)
PY=$1; DIST=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); LABEL=$3
LOG=$REPO/logs/wheel_check_$LABEL.log
mkdir -p logs; rm -f "logs/wheel_check_$LABEL.done"
WORK=$(mktemp -d /tmp/aer-metal-check-$LABEL.XXXXXX)
{
  set -e
  echo "== $(date) python=$PY dist=$DIST work=$WORK"
  uv venv -q --python "$PY" "$WORK/venv"
  "$WORK/venv/bin/python" -c "import platform,sys; print(sys.version, platform.machine())"
  uv pip install -q --python "$WORK/venv/bin/python" "$DIST" pytest qiskit-aer scipy
  cp -R tests "$WORK/tests"
  cd "$WORK"
  "$WORK/venv/bin/python" -c "import aer_metal, os; print('installed at', os.path.dirname(aer_metal.__file__), aer_metal.__version__); assert '$REPO' not in aer_metal.__file__"
  "$WORK/venv/bin/python" -m pytest -q -p no:cacheprovider tests
  cat > readme_example.py <<'PYEOF'
from qiskit import QuantumCircuit, transpile
from aer_metal import MetalSimulator, metal_statevector

qc = QuantumCircuit(3)
qc.h(0); qc.cx(0, 1); qc.cx(1, 2)
qc.measure_all()

backend = MetalSimulator()
counts = backend.run(transpile(qc, backend), shots=4096, seed_simulator=1).result().get_counts()
print(counts)
assert set(counts) == {"000", "111"} and abs(counts["000"] - 2048) < 200
sv = metal_statevector(qc.remove_final_measurements(inplace=False))
print(sv)

from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
nm = NoiseModel()
nm.add_all_qubit_quantum_error(depolarizing_error(1e-3, 1), ["rz", "sx", "x"])
nm.add_all_qubit_quantum_error(depolarizing_error(1e-2, 2), ["cx"])
nm.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.02, 0.98]]))
backend = MetalSimulator(noise_model=nm)
res = backend.run(transpile(qc, backend), shots=10000, seed_simulator=1).result()
counts = res.get_counts()
print(counts, res.results[0].metadata.get("method"))
good = counts.get("000", 0) + counts.get("111", 0)
assert 0.85 * 10000 < good < 0.99 * 10000, good
PYEOF
  "$WORK/venv/bin/python" readme_example.py
  echo "== OK"
} > "$LOG" 2>&1
rc=$?
echo $rc > "$REPO/logs/wheel_check_$LABEL.done"
tail -4 "$LOG"
[ $rc -eq 0 ] && rm -rf "$WORK"
exit $rc
