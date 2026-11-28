#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/d/LatentState-assets/retrostar-reproduction
PYTHON=/tmp/retrostar-isolated/env-py37/bin/python
export PYTHONHASHSEED=1234
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" "$ROOT/verify_source.py"
trap '"$PYTHON" "$ROOT/verify_source.py"' EXIT
"$PYTHON" "$ROOT/verify_environment.py" > "$ROOT/receipts/environment-check.log" 2>&1
"$PYTHON" -m pip freeze > "$ROOT/receipts/pip-freeze.txt"
"$ROOT/tools/bin/micromamba" list -p /tmp/retrostar-isolated/env-py37 --explicit > "$ROOT/receipts/environment-explicit.txt"
/usr/bin/time -v "$PYTHON" "$ROOT/smoke_runner.py" > "$ROOT/receipts/smoke-stdout.log" 2> "$ROOT/receipts/smoke-stderr.log"
"$PYTHON" "$ROOT/verify_source.py"
