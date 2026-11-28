#!/bin/bash
set -Eeuo pipefail
R=/mnt/d/LatentState-assets/directmultistep-reproduction
export CUDA_VISIBLE_DEVICES='' TMPDIR="$R/preflight/tmp" XDG_CACHE_HOME="$R/preflight/cache" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R/source/src" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mode="$1"
L="$R/preflight/logs/flash10m-single-$mode-$(date -u +%Y%m%dT%H%M%SZ)"
exec > >(tee "$L.log") 2>&1
trap 'ec=$?; printf "%s\n" "$ec" > "$L.exitcode"' EXIT
"$R/preflight/venv/bin/python" -u "$R/tools/run_flash10m_single.py" "$mode"
