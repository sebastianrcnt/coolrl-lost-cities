#!/bin/bash
# Run inside tmux. Each invocation uses the 3090 lock and Docker.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/tmp
logs=$(mktemp -d runs/tmp/test-batch-XXXXXX)
echo "$logs"
export SAVE_EVERY=2 TRACE=0 SAME_SEED=1
unset GAE_LAMBDAS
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

# Exercise both endpoints and the default with all other settings identical.
unset LEARNING_RATES
MODELS=3 GAE_LAMBDAS=0,0.97,1 REPEAT=1 bash cuda/run.sh 3 17 > "$logs/gae"
gae=$(head -1 "$logs/gae")
cmp "$gae/state.bin.1" "$(head -1 "$logs/solo0")/state.bin"
for i in 0 2; do
  lambda=$((i / 2))
  MODELS=1 GAE_LAMBDAS=$lambda REPEAT=0 bash cuda/run.sh 3 17 > "$logs/gae$i"
  cmp "$gae/state.bin.$i" "$(head -1 "$logs/gae$i")/state.bin"
  if cmp -s "$gae/state.bin.$i" "$gae/state.bin.1"; then
    echo "Expected GAE lambda $lambda to differ from the default" >&2
    exit 1
  fi
done
echo "Batched GAE endpoints match standalone training; 0.97 matches the default."
