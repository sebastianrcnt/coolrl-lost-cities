#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source cuda/bidi_flags.sh
mkdir -p runs/tmp
out=$(mktemp -d runs/tmp/bidi-check-XXXXXX)
echo "$out"
exec 9>.compute.lock
flock 9
mount=()
if [[ -n ${1:-} ]]; then
  test -f "$1"
  mount=(-v "$(realpath "$1"):/in.bin:ro")
fi
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -e SHAPE_FLAGS="$shape_flags" \
  --gpus device=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46 \
  -v "$PWD/cuda:/src:ro" -v "$PWD/$out:/out" "${mount[@]}" \
  -w /out -e HOME=/tmp --entrypoint bash nvidia/cuda:13.0.1-devel-ubuntu24.04 -ec '
    args=()
    if [[ -f /in.bin ]]; then args=(/in.bin); fi
    read -ra shape <<< "$SHAPE_FLAGS"
    for mode in original fused; do
      if [[ $mode == original && $SHAPE_FLAGS == *-DBIDI_VALUE* ]]; then continue; fi
      flags=()
      if [[ $mode == fused ]]; then flags=(-DPPO_BIDI_FUSED); fi
      nvcc -DPPO_BIDI "${flags[@]}" "${shape[@]}" --default-stream per-thread -O3 -std=c++17 -arch=sm_86 /src/check_bidi.cu -lcublas -lcublasLt -o /out/check
      /out/check "${args[@]}"
      mv vjp.bin "$mode.bin"
    done
  '
flock -u 9
for mode in original fused; do
  if [[ $mode == original && ${BIDI_CRITIC:-mlp} == transformer ]]; then continue; fi
  echo "$mode"
  JAX_PLATFORMS=cpu uv run python cuda/bidi_reference.py "$out/$mode.bin" "$depth" "$repeat" "$width" "$ff" "$mix" "$norm"
done
if [[ ${BIDI_CRITIC:-mlp} == transformer ]]; then
  JAX_PLATFORMS=cpu uv run python cuda/value_reference.py "$out/value.bin" "$value_width" "$value_depth"
fi
