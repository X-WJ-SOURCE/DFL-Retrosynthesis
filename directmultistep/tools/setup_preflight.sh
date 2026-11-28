#!/bin/bash
set -Eeuo pipefail
R=/mnt/d/LatentState-assets/directmultistep-reproduction
export TMPDIR="$R/preflight/tmp" UV_CACHE_DIR="$R/preflight/cache/uv" PIP_CACHE_DIR="$R/preflight/cache/pip" UV_LINK_MODE=copy
exec > >(tee -a "$R/preflight/logs/setup.log") 2>&1
trap 'ec=$?; printf "%s\n" "$ec" > "$R/preflight/logs/setup.exitcode"' EXIT
if [ ! -d "$R/preflight/python311" ]; then cp -a /home/USER/.local/share/uv/python/cpython-3.11.15-linux-x86_64-gnu "$R/preflight/python311"; fi
"$R/preflight/python311/bin/python3.11" --version
if [ ! -d "$R/preflight/venv" ]; then /home/USER/.local/bin/uv venv --python "$R/preflight/python311/bin/python3.11" "$R/preflight/venv"; fi
/home/USER/.local/bin/uv pip install --python "$R/preflight/venv/bin/python" --index-url https://download.pytorch.org/whl/cpu 'torch==2.3.0'
/home/USER/.local/bin/uv pip install --python "$R/preflight/venv/bin/python" --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r "$R/source/pyproject.toml"
"$R/preflight/venv/bin/python" -m pip --version || true
