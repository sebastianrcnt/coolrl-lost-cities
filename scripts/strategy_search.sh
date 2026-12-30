#!/bin/bash
# Run inside tmux. Each CUDA shard takes its own GPU lock.
set -euo pipefail
cd "$(dirname "$0")/.."
checkpoint=${1:?F PPO3000 checkpoint}
test -f "$checkpoint"
mkdir -p runs/tmp
root=$(mktemp -d runs/tmp/search-v1-XXXXXX)
export STRATEGY_ROOT="$root"
echo "$root"
bash scripts/strategy_bench.sh build --split test
bash scripts/strategy_bench.sh search prepare
TRAIN_GPU=3090 bash cuda/strategy_search.sh "$checkpoint" "$root/test" 0 26624 &
first=$!
TRAIN_GPU=3060 bash cuda/strategy_search.sh "$checkpoint" "$root/test" 26624 39878 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
(( status == 0 )) || exit 1
bash scripts/strategy_bench.sh search score
for model in f000 f032 f128 f512; do
  bash scripts/strategy_bench.sh score --split test --model "$model"
done
bash scripts/strategy_bench.sh compare --split test
