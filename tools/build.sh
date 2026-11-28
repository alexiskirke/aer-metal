#!/bin/sh
# Rebuild + editable-install the extension (arm64). uv is x86_64 here; the
# CMAKE_OSX_ARCHITECTURES define in pyproject.toml keeps the module native.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
uv pip install --python .venv/bin/python --no-build-isolation -e . > logs/build.log 2>&1
rc=$?
tail -3 logs/build.log
exit $rc
