#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${1:?runs/tmp directory}
[[ $root == runs/tmp/* && -d $root ]]
envdir=${JAX_ENV_DIR:-runs/tmp/scratch-ppo1000-HFdJMP}
case ${2:?hands, pairs or stability} in
  hands)
    platform=cpu
    opts=(--cpus 6)
    task=(scripts/past/gae_hands.py "$root" "${3:-runs/tmp/gae-five-CEtdte}")
    ;;
  pairs|stability)
    platform=cuda
    exec 9>.compute.gpu0.lock
    flock 9
    opts=(--gpus device=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e)
    task=("scripts/past/gae_$2.py" "$root")
    ;;
  *) exit 2 ;;
esac
docker run --rm --network none --user "$(id -u):$(id -g)" "${opts[@]}" \
  -v "$HOME/.local/share/uv/python:/opt/python:ro" -v "$(which uv):/usr/local/bin/uv:ro" \
  -v "$PWD:/work:ro" -v "$(realpath "$envdir/venv"):/out/venv:ro" -v "$PWD/$root:/work/$root" \
  -w /work -e HOME=/tmp -e PYTHONPATH=/work/src:/work -e TZ=Asia/Seoul \
  -e JAX_PLATFORMS="$platform" -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$(cat "$envdir/image")" uv run --offline --no-project --python /out/venv/bin/python \
  python -u "${task[@]}"
