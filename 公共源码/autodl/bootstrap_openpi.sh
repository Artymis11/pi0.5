#!/usr/bin/env bash
set -euo pipefail

openpi_commit=215abfb217dbac7d5f1273282331b9b1866c0479
openpi_url=https://github.com/Physical-Intelligence/openpi.git
project="${OPENPI_PROJECT:-/root/autodl-tmp/pi05}"
repo="${OPENPI_REPO:-$project/repo}"
uv_package_version=0.9.26
if [[ -x /root/miniconda3/bin/python3 ]]; then
    export PATH="/root/miniconda3/bin:$PATH"
fi
export GIT_LFS_SKIP_SMUDGE=1
export UV_CACHE_DIR="$project/cache/uv"
export UV_PYTHON_INSTALL_DIR="$project/cache/python"
export OPENPI_DATA_HOME="$project/cache/openpi"
export TMPDIR="$project/cache/tmp"

mkdir -p "$repo" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$OPENPI_DATA_HOME" "$TMPDIR"
mkdir -p "$project/runs" "$project/tools"

if ! command -v uv >/dev/null 2>&1; then
    tool_dir="$project/tools/uv"
    if [[ ! -x "$tool_dir/bin/uv" ]]; then
        python3 -m pip install --disable-pip-version-check --only-binary=:all: \
            --target "$tool_dir" "uv==$uv_package_version"
    fi
    export PATH="$tool_dir/bin:$PATH"
fi

if [[ ! -d "$repo/.git" ]]; then
    git -C "$repo" init
    git -C "$repo" remote add origin "$openpi_url"
fi
[[ "$(git -C "$repo" remote get-url origin)" == "$openpi_url" ]]
if [[ "$(git -C "$repo" rev-parse HEAD 2>/dev/null || true)" != "$openpi_commit" ]]; then
    git -C "$repo" fetch --depth 1 origin "$openpi_commit"
    git -C "$repo" checkout --detach "$openpi_commit"
fi
git -C "$repo" submodule update --init --recursive --depth 1

cd "$repo"
uv sync --locked --python 3.11
JAX_PLATFORMS=cpu uv run --locked python -c \
  'import jax, openpi; print("JAX", jax.__version__, jax.devices()); print("OpenPI", openpi.__path__)'
uv --version
git rev-parse HEAD
sha256sum uv.lock
df -h "$project"
