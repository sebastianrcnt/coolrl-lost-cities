#!/bin/bash
# Wait for all training and byte comparisons before scoring the frozen grid.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${1:?runs/tmp directory}
[[ $root == runs/tmp/* && -d $root ]]
envdir=${JAX_ENV_DIR:-runs/tmp/scratch-ppo1000-HFdJMP}
test -L "$envdir/venv/bin/python"
image=$(cat "$envdir/image")
docker image inspect "$image" >/dev/null
exec 8>"$root/eval.lock"
flock -n 8
trap 'echo "eval_exit=$? $(date -Is)" >>"$root/events"' EXIT
until [[ -e "$root/verified-5" ]]; do
    if grep -E '^(start |exit=)' "$root/events" | tail -1 | grep -q '^exit=[1-9]'; then exit 1; fi
    sleep 30
done
exec 9>.compute.gpu0.lock
flock 9
echo "evaluate $(date -Is)" >>"$root/events"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --gpus device=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e \
  -v "$HOME/.local/share/uv/python:/opt/python:ro" -v "$(which uv):/usr/local/bin/uv:ro" \
  -v "$PWD:/work:ro" -v "$(realpath "$envdir")/venv:/out/venv:ro" -v "$PWD/$root:/work/$root" \
  -w /work -e HOME=/tmp -e PYTHONPATH=/work/src -e TZ=Asia/Seoul \
  -e JAX_PLATFORMS=cuda -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$image" uv run --offline --no-project --python /out/venv/bin/python \
  python -u scripts/past/gae_investment.py "$root"
