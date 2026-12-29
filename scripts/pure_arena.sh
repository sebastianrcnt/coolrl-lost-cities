#!/bin/bash
# Start in tmux after all six seed-0 D runs have completed.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?runs/tmp directory with d50 through d97}
[[ $root == runs/tmp/* && -d $root ]]
envdir=${JAX_ENV_DIR:-runs/tmp/scratch-ppo1000-HFdJMP}
mkdir -p "$root/arena"
exec 9>.compute.lock
flock 9
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --gpus device=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46 \
  -v "$HOME/.local/share/uv/python:/opt/python:ro" -v "$(which uv):/usr/local/bin/uv:ro" \
  -v "$PWD:/work:ro" -v "$(realpath "$envdir/venv"):/out/venv:ro" \
  -v "$PWD/$root/arena:/work/$root/arena" \
  -w /work -e HOME=/tmp -e PYTHONPATH=/work/src:/work -e TZ=Asia/Seoul \
  -e JAX_PLATFORMS=cuda -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$(cat "$envdir/image")" uv run --offline --no-project --python /out/venv/bin/python \
  python -u scripts/pure_arena.py "$root"
