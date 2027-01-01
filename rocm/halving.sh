#!/usr/bin/env bash
# Build the Sequential Halving playouts: bash rocm/halving.sh output.so [hipcc flags]
# CPU=1 builds the host version with g++.
set -euo pipefail
out=$(realpath -m "${1:?output path required}")
shift
cd "$(dirname "$0")"
if [[ ${CPU:-0} == 1 ]]; then
  exec g++ -x c++ -O3 -ffp-contract=off -march=native -std=c++17 -fopenmp -fPIC -shared halving.hip -o "$out" "$@"
fi
mkdir -p "$(dirname "$out")"
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD:/src:ro" \
  -v "$(dirname "$out"):/out" "${IMAGE:-lost-cities-rocm:7.2.4}" \
  hipcc -O3 -ffp-contract=off -std=c++17 -fPIC -shared --offload-arch="${GFX:-gfx1201}" /src/halving.hip \
  -o "/out/$(basename "$out")" "$@"
