#!/bin/bash
set -Eeuo pipefail
R=/mnt/d/LatentState-assets/directmultistep-reproduction
export TMPDIR="$R/preflight/tmp" UV_CACHE_DIR="$R/preflight/cache/uv" UV_LINK_MODE=copy UV_HTTP_TIMEOUT=90 UV_HTTP_RETRIES=1 UV_CONCURRENT_DOWNLOADS=4 PIP_CACHE_DIR="$R/preflight/cache/pip" PYTHONDONTWRITEBYTECODE=1
exec > >(tee "$R/preflight/logs/install-cpu-local.log") 2>&1
trap 'ec=$?; printf "%s\n" "$ec" > "$R/preflight/logs/install-cpu-local.exitcode"' EXIT
printf 'COMMAND: uv pip install --python %s --index-url https://pypi.tuna.tsinghua.edu.cn/simple %s -r %s\n' "$R/preflight/venv/bin/python" "$R/downloads/torch-2.3.0+cpu-cp311-cp311-linux_x86_64.whl" "$R/source/pyproject.toml"
/home/USER/.local/bin/uv pip install --python "$R/preflight/venv/bin/python" --index-url https://pypi.tuna.tsinghua.edu.cn/simple "$R/downloads/torch-2.3.0+cpu-cp311-cp311-linux_x86_64.whl" -r "$R/source/pyproject.toml"
