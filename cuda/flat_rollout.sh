#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
checkpoint=${1:?F PPO3000 checkpoint required}
test -f "$checkpoint"
games=${2:-256}
WORLDS=${WORLDS:-32}
STOCK=${STOCK:-44}
[[ $STOCK =~ ^([1-9]|[1-3][0-9]|4[0-4])$ ]] || exit 2
[[ $WORLDS =~ ^(32|128|512)$ ]] || exit 2
[[ $games =~ ^[0-9]+$ ]] || exit 2
d=$(mktemp -d runs/tmp/flat-rollout-XXXXXX)
echo "$d"
echo "$WORLDS" > "$d/worlds"
echo "$STOCK" > "$d/stock"
case "${TRAIN_GPU:-3090}" in
  3090) gpu=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46; exec 9>.compute.lock ;;
  3060) gpu=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e; exec 9>.compute.gpu0.lock ;;
  *) exit 2 ;;
esac
flock 9
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --gpus "device=$gpu" \
  -v "$PWD:/work:ro" -v "$PWD/$d:/out" -v "$(realpath "$checkpoint"):/input.bin:ro" \
  -w /work -e STOCK="$STOCK" -e WORLDS="$WORLDS" -e GAMES="$games" -e HOME=/tmp --entrypoint bash nvidia/cuda:13.0.1-devel-ubuntu24.04 -ec '
    nvcc -DFLAT_STOCK="$STOCK" -DFLAT_WORLDS="$WORLDS" -DSETS_KERNEL=0 -DPPO_SETS=6 --default-stream per-thread -O3 -std=c++17 -arch=sm_86 cuda/flat_rollout.cu -lcublas -lcublasLt -o /out/check
    /out/check /input.bin /out "$GAMES"
  '
flock -u 9
JAX_PLATFORMS=cpu uv run python -m scripts.flat_rollout "$d"
