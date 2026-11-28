#!/bin/bash
set -Eeuo pipefail
R=/mnt/d/LatentState-assets/directmultistep-reproduction
export CUDA_VISIBLE_DEVICES='' TMPDIR="$R/preflight/tmp" XDG_CACHE_HOME="$R/preflight/cache" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R/source/src" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
stamp=$(date -u +%Y%m%dT%H%M%SZ)
L="$R/preflight/logs/e2-$stamp"
exec > >(tee "$L.log") 2>&1
trap 'ec=$?; printf "%s\n" "$ec" > "$L.exitcode"' EXIT
printf 'CHECKPOINT PHASE: generate first unfinished item\n'
"$R/preflight/venv/bin/python" -u "$R/tools/run_e2.py" run --stop-after 1
printf 'RESUME PHASE: verify skip and complete remaining items\n'
"$R/preflight/venv/bin/python" -u "$R/tools/run_e2.py" run
printf 'FULL RESUME PHASE: verify all three skipped\n'
"$R/preflight/venv/bin/python" -u "$R/tools/run_e2.py" run
printf 'OFFLINE PHASE: recompute from saved raw candidates without loading model\n'
"$R/preflight/venv/bin/python" -u "$R/tools/run_e2.py" offline
