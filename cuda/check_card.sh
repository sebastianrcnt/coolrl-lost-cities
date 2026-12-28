#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
checkpoint=${1:?Card Head v2 checkpoint required}
test -f "$checkpoint"
[[ ${CARD_HEAD:-1} =~ ^[1234]$ ]] || exit 2
d=$(mktemp -d runs/tmp/card-check-XXXXXX)
echo "$d"
exec 9>.compute.lock
flock 9
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --gpus device=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46 \
  -v "$PWD:/work:ro" -v "$PWD/$d:/out" -v "$(realpath "$checkpoint"):/input.bin:ro" \
  -w /work -e HOME=/tmp -e CARD_HEAD="${CARD_HEAD:-1}" --entrypoint bash nvidia/cuda:13.0.1-devel-ubuntu24.04 -ec '
    nvcc -DPPO_CARD_HEAD="$CARD_HEAD" --default-stream per-thread -O3 -std=c++17 -arch=sm_86 cuda/check_card.cu -lcublas -lcublasLt -o /out/check
    /out/check /input.bin /out/data
  '
flock -u 9
JAX_PLATFORMS=cpu uv run python cuda/check_card.py "$checkpoint" "$d/data"
