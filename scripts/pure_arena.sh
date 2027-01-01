#!/bin/bash
# Start in tmux after all six runs of one training seed have completed.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?runs/tmp directory with d50 through d97}
[[ $root == runs/tmp/* && -d $root ]]
envdir=${JAX_ENV_DIR:-runs/tmp/scratch-ppo1000-HFdJMP}
script=pure_arena
extra=()
if [[ ${RECORD_MOVES:-0} == direct ]]; then script=sets_direct; fi
if [[ ${RECORD_MOVES:-0} == length ]]; then script=sets_length_matches; fi
if [[ ${RECORD_MOVES:-0} == sets ]]; then
  script=suit_arena
  extra=(--sets --update "${SETS_UPDATE:-500}")
fi
if [[ ${RECORD_MOVES:-0} == suits ]]; then script=suit_arena; fi
if [[ ${RECORD_MOVES:-0} == 1 ]]; then script=pure_replay; fi
if [[ ${RECORD_MOVES:-0} == gae ]]; then script=gae_replay; fi
if [[ ${ARENA:-} == meta ]]; then script=meta_arena; fi
if [[ ${ARENA:-} == gamma ]]; then script=gamma_arena; fi
if [[ ${ARENA:-} == seeds ]]; then script=seed_arena; fi
if [[ ${ARENA:-} == six ]]; then script=six_arena; fi
[[ -e scripts/$script.py ]] || script=past/$script
mkdir -p "$root/arena"
case ${TRAIN_GPU:-3090} in
  3090) gpu=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46; exec 9>.compute.lock ;;
  3060) gpu=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e; exec 9>.compute.gpu0.lock ;;
  *) exit 2 ;;
esac
flock 9
labels=()
if [[ -n ${LC_RUN_TOKEN:-} ]]; then labels+=(--label "lc.run=$LC_RUN_TOKEN"); fi
docker run --rm --network none --user "$(id -u):$(id -g)" \
  "${labels[@]}" \
  --gpus "device=$gpu" \
  -v "$HOME/.local/share/uv/python:/opt/python:ro" -v "$(which uv):/usr/local/bin/uv:ro" \
  -v "$PWD:/work:ro" -v "$(realpath "$envdir/venv"):/out/venv:ro" \
  -v "$PWD/$root/arena:/work/$root/arena" \
  -w /work -e HOME=/tmp -e PYTHONPATH=/work/src:/work -e TZ=Asia/Seoul \
  -e JAX_PLATFORMS=cuda -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  "$(cat "$envdir/image")" uv run --offline --no-project --python /out/venv/bin/python \
  python -u "scripts/$script.py" "$root" "${2:-0}" "${extra[@]}"
