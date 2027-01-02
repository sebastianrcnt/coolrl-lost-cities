#!/usr/bin/env bash
# Run a Python script on the Radeon GPU: bash rocm/run.sh scripts/train.py [args]
# UNIFORM=1 also builds the color kernels for color_uniform, the ablation without attention
# scores in the actor. Its critic keeps them.
set -euo pipefail
# A run must survive a lost connection. Pueue sets PUEUE_GROUP for its tasks.
: "${PUEUE_GROUP:-${TMUX:?start this script from Pueue or inside tmux}}"
cd "$(dirname "$0")/.."
[[ $# -gt 0 ]] || { echo "usage: bash rocm/run.sh script.py [args]" >&2; exit 2; }
exec 9>.compute.lock
# A queued run waits for a run started outside the queue.
if [[ -n ${PUEUE_GROUP:-} ]]; then flock 9; else
  flock -n 9 || { echo "GPU is busy" >&2; exit 1; }
fi
mkdir -p runs/tmp

if [[ -c /dev/dxg ]]; then
  devices=(--device /dev/dxg -v /usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro)
else
  render=$(realpath -e "${RENDER_DEVICE:-/dev/dri/renderD128}")
  [[ $render =~ ^/dev/dri/renderD[0-9]+$ && -c $render && -c /dev/kfd ]] ||
    { echo "Check /dev/kfd and RENDER_DEVICE" >&2; exit 1; }
  devices=(--device /dev/kfd --device "$render" --group-add "$(stat -c %g /dev/kfd)")
fi

# Command buffers crash the first PPO update on WSL2. Without autotuning, XLA would pick slow
# Triton BF16 products, so both are fixed to keep runs fast and reproducible.
flags="--xla_gpu_enable_command_buffer= --xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false"
if [[ ${PURE_GFX1201:-0} == 1 ]]; then
  # Frozen choices from the native 7.2.4 image. Deterministic XLA handles cache misses.
  [[ -z ${XLA_FLAGS+x} && ! -c /dev/dxg && ${GFX:-gfx1201} == gfx1201 ]] ||
    { echo "PURE_GFX1201 requires native gfx1201 and no XLA_FLAGS override" >&2; exit 2; }
  export MLP_ONLY=1
  flags="--xla_gpu_enable_command_buffer= --xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=2"
  flags+=" --xla_gpu_load_autotune_results_from=/work/rocm/pure-gfx1201.textproto"
fi
docker run --rm --network none --user "$(id -u):$(id -g)" --shm-size 8G \
  "${devices[@]}" \
  -e XLA_FLAGS="${XLA_FLAGS-$flags} --xla_gpu_deterministic_ops=true" -e PYTHONHASHSEED=0 \
  -e HOME=/tmp -e PYTHONPATH=/work/src -e UNIFORM -e MLP_ONLY \
  -v "$PWD:/work:ro" -v "$PWD/runs:/work/runs" -w /work \
  "${IMAGE:-lost-cities-rocm:7.2.4}" bash -c '
    # Transformer actors use these kernels. Other models ignore them.
    if [[ $MLP_ONLY == 1 ]]; then exec python -u "$@"; fi
    include=$(python -c "import jax; print(jax.ffi.include_dir())")
    build() {
      hipcc -O3 -std=c++17 -fPIC -shared --offload-arch='"${GFX:-gfx1201}"' -I"$include" \
        "rocm/$1.hip" -o "/tmp/${2:-$1}.so" "${@:3}" ||
        { echo "warning: transformer actors will use slow generic kernels" >&2; false; }
    }
    build attention & attention=$!
    build colors && export COLORS_HIP=/tmp/colors.so
    if [[ -n $UNIFORM && -n $COLORS_HIP ]] && build colors uniform -DUNIFORM; then
      export COLORS_HIP=/tmp/uniform.so:/tmp/colors.so
    fi
    wait $attention && export BIDI_HIP=/tmp/attention.so
    exec python -u "$@"' run "$@"
