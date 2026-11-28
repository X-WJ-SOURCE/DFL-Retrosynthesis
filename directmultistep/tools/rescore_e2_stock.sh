#!/bin/bash
set -Eeuo pipefail
R=/mnt/d/LatentState-assets/directmultistep-reproduction
export CUDA_VISIBLE_DEVICES='' TMPDIR="$R/preflight/tmp" XDG_CACHE_HOME="$R/preflight/cache" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R/source/src" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
stamp=$(date -u +%Y%m%dT%H%M%SZ)
L="$R/preflight/logs/e2-stock-rescore-$stamp"
exec > >(tee "$L.log") 2>&1
trap 'ec=$?; printf "%s\n" "$ec" > "$L.exitcode"' EXIT
printf 'COMMAND: %s -u %s\n' "$R/preflight/venv/bin/python" "$R/tools/rescore_e2_stock.py"
"$R/preflight/venv/bin/python" -u "$R/tools/rescore_e2_stock.py"
