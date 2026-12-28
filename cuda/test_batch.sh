#!/bin/bash
# Run inside tmux. Each invocation uses the 3090 lock and Docker.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/tmp
logs=$(mktemp -d runs/tmp/test-batch-XXXXXX)
echo "$logs"
export SAVE_EVERY=2 TRACE=0 SAME_SEED=1
MODELS=2 LEARNING_RATES=0.0003,0.0001 REPEAT=1 bash cuda/run.sh 3 17 > "$logs/batch"
batch=$(head -1 "$logs/batch")
for i in 0 1; do
  rates=(0.0003 0.0001)
  export LEARNING_RATES=${rates[i]} MODELS=1 REPEAT=0
  bash cuda/run.sh 3 17 > "$logs/solo$i"
  solo=$(head -1 "$logs/solo$i")
  cmp "$batch/state.bin.$i" "$solo/state.bin"
  cmp "$batch/state.bin.update2.$i" "$solo/state.bin.update2"
  bash cuda/run.sh --resume "$batch/state.bin.update2.$i" 1 > "$logs/resume$i"
  resumed=$(head -1 "$logs/resume$i")
  cmp "$resumed/state.bin" "$solo/state.bin"
done
if cmp -s "$batch/state.bin.0" "$batch/state.bin.1"; then
  echo "Expected different results for different rates" >&2
  exit 1
fi
echo "Batched rates, repeat and resume match standalone training."
