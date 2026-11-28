#!/bin/bash
set -Eeuo pipefail
R=/mnt/d/LatentState-assets/directmultistep-reproduction
export TMPDIR="$R/preflight/tmp" UV_CACHE_DIR="$R/preflight/cache/uv" UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1
exec > >(tee "$R/preflight/logs/repair-setuptools.log") 2>&1
trap 'ec=$?; printf "%s\n" "$ec" > "$R/preflight/logs/repair-setuptools.exitcode"' EXIT
printf '%s\n' 'COMMAND: uv pip install --python preflight/venv/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple setuptools==80.9.0'
/home/USER/.local/bin/uv pip install --python "$R/preflight/venv/bin/python" --index-url https://pypi.tuna.tsinghua.edu.cn/simple setuptools==80.9.0
"$R/preflight/venv/bin/python" -c 'import torch,lightning,pkg_resources; print("IMPORT_PASS",torch.__version__,lightning.__version__)'
