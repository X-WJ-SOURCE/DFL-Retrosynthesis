#!/bin/bash
set -Eeuo pipefail
R=/mnt/d/LatentState-assets/directmultistep-reproduction
export CUDA_VISIBLE_DEVICES='' TMPDIR="$R/preflight/tmp" XDG_CACHE_HOME="$R/preflight/cache" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R/source/src" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec > >(tee "$R/preflight/logs/run-single.log") 2>&1
trap 'ec=$?; printf "%s\n" "$ec" > "$R/preflight/logs/run-single.exitcode"' EXIT
printf 'COMMAND: %s\n' "$R/preflight/venv/bin/python -u $R/tools/run_single.py"
"$R/preflight/venv/bin/python" -u "$R/tools/run_single.py"
