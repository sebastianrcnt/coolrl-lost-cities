#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
checkpoint=${1:?Deep Sets checkpoint required}
test -f "$checkpoint"
DEEP_SETS=${DEEP_SETS:-1}
source cuda/sets_flags.sh
[[ $DEEP_SETS =~ ^[1-9]$ ]] || exit 2
d=$(mktemp -d runs/tmp/sets-check-XXXXXX)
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
  -w /work -e SETS_BONUS_WEIGHT="$bonus_weight" -e SETS_KERNEL="$sets_kernel" -e DEEP_SETS="$DEEP_SETS" -e HOME=/tmp --entrypoint bash nvidia/cuda:13.0.1-devel-ubuntu24.04 -ec '
    nvcc -DSETS_BONUS_WEIGHT="$SETS_BONUS_WEIGHT" -DSETS_KERNEL="$SETS_KERNEL" -DPPO_SETS="$DEEP_SETS" --default-stream per-thread -O3 -std=c++17 -arch=sm_86 cuda/check_sets.cu -lcublas -lcublasLt -o /out/check
    /out/check /input.bin /out/data
  '
flock -u 9
JAX_PLATFORMS=cpu uv run python cuda/check_sets.py "$checkpoint" "$d/data" "${SETS_KERNEL:-reference}" "$bonus_weight"
