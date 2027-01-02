#!/usr/bin/env bash
# Run a Python script with JAX on an NVIDIA GPU: bash cuda/jax.sh 3090 scripts/train.py [args]
# COLORS_CUDA names the kernels that cuda/colors.sh built, as paths from the repository root.
set -euo pipefail
: "${PUEUE_GROUP:-${TMUX:?start this script from Pueue or inside tmux}}"
cd "$(dirname "$0")/.."
[[ $# -gt 1 ]] || { echo "usage: bash cuda/jax.sh 3090|3060 script.py [args]" >&2; exit 2; }
case $1 in
  3090) id=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46 lock=.compute.lock ;;
  3060) id=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e lock=.compute.gpu0.lock ;;
  *) echo "unknown GPU $1" >&2; exit 2 ;;
esac
shift
# Every clone on the server shares the locks of the first one.
home=$HOME/ml/coolrl-lost-cities
[[ -d $home ]] || home=$PWD
exec 9>>"$home/$lock"
if [[ -n ${PUEUE_GROUP:-} ]]; then flock 9; else
  flock -n 9 || { echo "GPU is busy" >&2; exit 1; }
fi
kernels=
for path in $(tr : " " <<<"${COLORS_CUDA:-}"); do
  [[ -f $path ]] || { echo "no kernels at $path" >&2; exit 2; }
  kernels+=${kernels:+:}/work/$path
done
docker run --rm --network none --user "$(id -u):$(id -g)" --gpus "device=$id" \
  -e COLORS_CUDA="$kernels" -e PYTHONHASHSEED=0 -e HOME=/tmp -e PYTHONPATH=/work/src \
  -e XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true" \
  -v "$PWD:/work:ro" -v "$PWD/runs:/work/runs" -w /work \
  "${IMAGE:-lost-cities-jax-cuda:0.10.2}" python -u "$@"
