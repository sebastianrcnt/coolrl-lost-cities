#!/bin/bash
# Eight fixed seeds per sweep. Run from tmux on the host.
set -euo pipefail
cd "$(dirname "$0")/.."
updates=${1:-20}
[[ $updates =~ ^[1-9][0-9]*$ ]] && ((updates >= 3)) || exit 2
exec 9>.compute.lock
flock -n 9
mkdir -p runs/tmp
out=$(mktemp -d runs/tmp/bench-batch-XXXXXX)
echo "$out"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --gpus device=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46 \
  -v "$PWD/cuda:/cuda:ro" -v "$PWD/$out:/out" -w /out -e HOME=/tmp \
  --entrypoint bash nvidia/cuda:13.0.1-devel-ubuntu24.04 -ec '
  for size in 1 2 4 8; do
    nvcc --default-stream per-thread -DPPO_MODELS="$size" -O3 -std=c++17 \
      -arch=sm_86 /cuda/main.cu -lcublas -lcublasLt -o "train$size"
    for ((seed=0; seed<8; seed+=size)); do
      tag=$size-$seed
      date +%s.%N > "$tag.start"
      ./train"$size" "$1" "$seed" "$tag.bin" > "$tag.log" 2>"$tag.config"
      date +%s.%N > "$tag.end"
      echo "models=$size first_seed=$seed"
    done
  done
' bash "$updates"
result=0
for size in 2 4 8; do
  for ((i=0; i<8; i++)); do
    cmp "$out/1-$i.bin" "$out/$size-$((i/size*size)).bin.$((i%size))" || result=1
  done
done
if ((result == 0)); then echo "All 24 checkpoints match solo runs."; fi
exit "$result"
