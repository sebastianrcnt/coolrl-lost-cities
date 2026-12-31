#!/bin/bash
# Run from a tmux session after both pure_train.sh jobs have finished.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=runs/tmp/strategy-d
mkdir -p "$root"
for gpu in 3090 3060; do test -f "runs/tmp/pured/$gpu.done"; done
uv run python scripts/past/pure_check.py runs/tmp/pured > "$root/checkpoints.csv"
STRATEGY_ROOT="$root" bash scripts/strategy_data.sh collect
STRATEGY_ROOT="$root" bash scripts/strategy_data.sh infer
bash scripts/strategy_score.sh --ending-exercise runs/tmp/pured
bash scripts/strategy_score.sh --fixtures
bash scripts/strategy_score.sh --quiz
bash scripts/strategy_score.sh --pairs
bash scripts/strategy_score.sh --tempo --output "$root/tempo-pairs.csv" \
  --denial-output "$root/denial-pairs.csv"
bash scripts/strategy_score.sh --pace
bash scripts/pure_arena.sh runs/tmp/pured
