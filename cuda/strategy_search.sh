#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
checkpoint=${1:?F PPO3000 checkpoint required}
test -f "$checkpoint"
[[ ${3:-} =~ ^[0-9]+$ && ${4:-} =~ ^[0-9]+$ ]] || exit 2
d=${2:?directory}
start=${3:?start}
end=${4:?end}
[[ $d == runs/tmp/* && -f $d/queries.bin ]] || exit 2
case "${TRAIN_GPU:-3090}" in
  3090) gpu=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46; exec 9>.compute.lock ;;
  3060) gpu=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e; exec 9>.compute.gpu0.lock ;;
  *) exit 2 ;;
esac
flock 9
sha256sum "$checkpoint" | cut -d" " -f1 > "$d/weights-$start.txt"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --gpus "device=$gpu" \
  -v "$PWD:/work:ro" -v "$PWD/$d:/out" -v "$(realpath "$checkpoint"):/input.bin:ro" \
  -w /work -e START="$start" -e END="$end" -e HOME=/tmp --entrypoint bash nvidia/cuda:13.0.1-devel-ubuntu24.04 -ec '
    nvcc -DSETS_KERNEL=0 -DPPO_SETS=6 --default-stream per-thread -O3 -std=c++17 -arch=sm_86 cuda/strategy_search.cu -lcublas -lcublasLt -o /out/check-$START
    /out/check-$START /input.bin /out/queries.bin /out/answers-$START.bin "$START" "$END"
  '
flock -u 9
