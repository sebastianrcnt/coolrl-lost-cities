#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
envdir=${JAX_ENV_DIR:-runs/tmp/scratch-ppo1000-HFdJMP}
root=${STRATEGY_ROOT:-runs/tmp/strategy-d}
[[ $root == runs/tmp/* && -d $root ]]
case ${1:-} in
  --sets-low) script=scripts/past/sets_low_lambda.py; shift ;;
  --sets-gap) script=scripts/past/sets_bonus_gap.py; shift ;;
  --sets-threshold) script=scripts/past/sets_length_threshold.py; shift ;;
  --sets-length) script=scripts/past/sets_length_probe.py; shift ;;
  --sets-aux) script=scripts/past/sets_aux_probe.py; shift ;;
  --sets) script=scripts/sets_strategy.py; shift ;;
  --tempo) script=scripts/strategy_advanced.py; shift ;;
  --fixtures) script=scripts/strategy_fixtures.py; shift ;;
  --pairs) script=scripts/past/strategy_pairs.py; shift ;;
  --quiz) script=scripts/past/strategy_quiz.py; shift ;;
  --pace) script=scripts/past/strategy_pace.py; shift ;;
  *) script=scripts/past/strategy_report.py ;;
esac
docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 3 \
  -v "$HOME/.local/share/uv/python:/opt/python:ro" -v "$(which uv):/usr/local/bin/uv:ro" \
  -v "$PWD:/work:ro" -v "$(realpath "$envdir/venv"):/out/venv:ro" -v "$PWD/$root:/work/$root" \
  -w /work -e HOME=/tmp -e PYTHONPATH=/work/src:/work -e TZ=Asia/Seoul \
  -e JAX_PLATFORMS=cpu -e OPENBLAS_NUM_THREADS=1 \
  "$(cat "$envdir/image")" uv run --offline --no-project --python /out/venv/bin/python \
  python -u "$script" "$@"
