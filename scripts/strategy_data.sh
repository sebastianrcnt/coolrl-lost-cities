#!/bin/bash
# CPU-only fixed positions and matched policy probabilities.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${STRATEGY_ROOT:-runs/tmp/strategy-d}
envdir=${JAX_ENV_DIR:-runs/tmp/scratch-ppo1000-HFdJMP}
[[ $root == runs/tmp/* ]]
mkdir -p "$root"
docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 6 \
  -v "$HOME/.local/share/uv/python:/opt/python:ro" -v "$(which uv):/usr/local/bin/uv:ro" \
  -v "$PWD:/work:ro" -v "$(realpath "$envdir/venv"):/out/venv:ro" -v "$PWD/$root:/work/$root" \
  -w /work -e HOME=/tmp -e PYTHONPATH=/work/src:/work -e TZ=Asia/Seoul \
  -e JAX_PLATFORMS=cpu -e OPENBLAS_NUM_THREADS=2 \
  "$(cat "$envdir/image")" uv run --offline --no-project --python /out/venv/bin/python \
  python -u scripts/strategy_data.py --root "$root" "$@"
