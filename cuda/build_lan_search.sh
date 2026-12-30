#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
site=${1:?output directory}
mkdir -p "$site"
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work:ro" -v "$(realpath "$site"):/out" -w /work \
  --entrypoint nvcc nvidia/cuda:13.0.1-devel-ubuntu24.04 \
  -DSETS_KERNEL=0 -DPPO_SETS=6 --default-stream per-thread -O3 -std=c++17 \
  -arch=sm_86 cuda/lan_search.cu -lcublas -lcublasLt -o /out/lan_search
