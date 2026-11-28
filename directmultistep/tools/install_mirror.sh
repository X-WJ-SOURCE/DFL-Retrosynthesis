#!/bin/bash
set -Eeuo pipefail
R=/mnt/d/LatentState-assets/directmultistep-reproduction
export TMPDIR="$R/preflight/tmp" UV_CACHE_DIR="$R/preflight/cache/uv" UV_LINK_MODE=copy UV_HTTP_TIMEOUT=180 UV_HTTP_RETRIES=1
exec > >(tee "$R/preflight/logs/install-mirror.log") 2>&1
trap 'ec=$?; printf "%s\n" "$ec" > "$R/preflight/logs/install-mirror.exitcode"' EXIT
/home/USER/.local/bin/uv pip install --python "$R/preflight/venv/bin/python" --index-url https://mirrors.aliyun.com/pypi/simple -r "$R/source/pyproject.toml"
