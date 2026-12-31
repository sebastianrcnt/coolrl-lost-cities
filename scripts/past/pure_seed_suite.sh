#!/bin/bash
# Fixed-bank CPU evaluation of one independently trained seed.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${1:?runs/tmp seed directory}
seed=${2:?training seed}
bank=${3:-runs/tmp/strategy-d}
[[ "$root" == runs/tmp/* && -f $root/3090.done && -f $root/3060.done ]]
export STRATEGY_ROOT="$root/strategy"
out=$STRATEGY_ROOT
mkdir -p "$out"
uv run python scripts/past/pure_check.py "$root" --seed "$seed" > "$out/checkpoints.csv"
awk -F, 'NR>1 && $5!="True" {exit 1} END{if (NR!=25) exit 1}' "$out/checkpoints.csv"
cp "$bank"/positions.{npz,json} "$out/"
bash scripts/strategy_data.sh infer --checkpoints "$root"
bash scripts/strategy_score.sh --root "$out" --out "$out" --ending-exercise "$root"
bash scripts/strategy_score.sh --fixtures --root "$out/fixtures" --checkpoints "$root"
bash scripts/strategy_score.sh --pairs --root "$root" --output "$out/pairs" --train-seed "$seed"
bash scripts/strategy_score.sh --tempo --root "$out" --output "$out/tempo-pairs.csv" \
  --denial-output "$out/denial-pairs.csv"
bash scripts/strategy_score.sh --pace --root "$root" --out "$out/pace"
awk 'NR==1||FNR>1' "$out"/pace/d*-*.csv >"$out/pace.csv"
touch "$out/done"
