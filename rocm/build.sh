#!/usr/bin/env bash
# Send only the needed files, not runs/, as the build context.
set -euo pipefail
cd "$(dirname "$0")/.."
target=native
[[ ! -c /dev/dxg ]] || target=wsl
tar -c rocm/Dockerfile pyproject.toml uv.lock |
  docker build --target "$target" -f rocm/Dockerfile -t "${IMAGE:-lost-cities-rocm:7.2.4}" -
