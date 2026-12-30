#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
checkpoint=${1:?Card Head v2 checkpoint required}
test -f "$checkpoint"
[[ ${CARD_HEAD:-1} =~ ^[1234567]$ ]] || exit 2
d=$(mktemp -d runs/tmp/card-check-XXXXXX)
echo "$d"
case "${TRAIN_GPU:-3090}" in
  3090) gpu=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46; exec 9>.compute.lock ;;
  3060) gpu=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e; exec 9>.compute.gpu0.lock ;;
  *) exit 2 ;;
esac
flock 9
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --gpus "device=$gpu" \
  -v "$PWD:/work:ro" -v "$PWD/$d:/out" -v "$(realpath "$checkpoint"):/input.bin:ro" \
  -w /work -e HOME=/tmp -e CARD_HEAD="${CARD_HEAD:-1}" --entrypoint bash nvidia/cuda:13.0.1-devel-ubuntu24.04 -ec '
    nvcc -DPPO_CARD_HEAD="$CARD_HEAD" --default-stream per-thread -O3 -std=c++17 -arch=sm_86 cuda/check_card.cu -lcublas -lcublasLt -o /out/check
    /out/check /input.bin /out/data
  '
flock -u 9
JAX_PLATFORMS=cpu uv run python cuda/check_card.py "$checkpoint" "$d/data"
