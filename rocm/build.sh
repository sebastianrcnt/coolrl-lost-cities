#!/usr/bin/env bash
# Send only the needed files, not runs/, as the build context.
set -euo pipefail
cd "$(dirname "$0")/.."
tar -c rocm/Dockerfile pyproject.toml uv.lock |
  docker build -f rocm/Dockerfile -t "${IMAGE:-lost-cities-rocm:7.2.4}" -
