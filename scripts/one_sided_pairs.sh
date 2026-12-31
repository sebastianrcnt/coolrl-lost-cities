#!/bin/bash
# CPU-only build and inference for scripts/one_sided_pairs.py. Existing predictions are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${ONE_SIDED_ROOT:-runs/tmp/one-sided}
envdir=${JAX_ENV_DIR:-runs/tmp/scratch-ppo1000-HFdJMP}
command=${1:?build, build-stay or infer}
shift
[[ $root == runs/tmp/* ]]
mkdir -p "$root"
docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 4 --cpu-shares 128 \
  -v "$HOME/.local/share/uv/python:/opt/python:ro" -v "$(which uv):/usr/local/bin/uv:ro" \
  -v "$PWD:/work:ro" -v "$(realpath "$envdir/venv"):/out/venv:ro" -v "$PWD/$root:/work/$root" \
  -w /work -e HOME=/tmp -e PYTHONPATH=/work/src:/work -e TZ=Asia/Seoul \
  -e JAX_PLATFORMS=cpu -e OPENBLAS_NUM_THREADS=2 \
  "$(cat "$envdir/image")" nice -n 19 uv run --offline --no-project --python /out/venv/bin/python \
  python -u -m scripts.one_sided_pairs "$command" --root "$root" "$@"
