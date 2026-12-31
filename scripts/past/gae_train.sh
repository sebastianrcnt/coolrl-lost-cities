#!/bin/bash
# Run from tmux. Reuse verified results on restart.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${1:?runs/tmp directory}
[[ $root == runs/tmp/* ]]
mkdir -p "$root"
exec 8>"$root/queue.lock"
flock -n 8
trap 'echo "exit=$? $(date -Is)" >>"$root/events"' EXIT
for seed in 1 2 3 4 5; do
    log="$root/train-$seed.log"
    if [[ -e "$root/verified-$seed" ]]; then continue; fi
    echo "start seed=$seed $(date -Is)" >>"$root/events"
    TRAIN_GPU=3060 MODELS=6 SAME_SEED=1 SAVE_EVERY=250 REPEAT=1 \
        GAE_LAMBDAS=0.50,0.60,0.70,0.80,0.90,0.97 \
        bash cuda/run.sh 3000 "$seed" >"$log" 2>&1
    out=$(head -1 "$log")
    for update in {250..3000..250}; do
        suffix=".update$update"
        if [[ $update == 3000 ]]; then suffix=""; fi
        for model in {0..5}; do
            cmp "$out/state.bin$suffix.$model" "$out/repeat.bin$suffix.$model"
        done
    done
    echo "$out" >"$root/verified-$seed"
    echo "verified seed=$seed $(date -Is)" >>"$root/events"
done
