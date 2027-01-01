#!/bin/bash
# Start one worker in tmux per GPU, pointing both at the same new directory.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${1:?runs/tmp directory}
gpu=${2:?3090 or 3060}
[[ $root == runs/tmp/* && ( $gpu == 3090 || $gpu == 3060 ) ]]
mkdir -p "$root"
for seed in {6..20}; do
    (
        flock -n 8 || exit 0
        [[ ! -s "$root/done-$seed" ]] || exit 0
        log="$root/train-$seed.log"
        echo "$(date -Is) start $gpu $seed" >>"$root/events"
        TRAIN_GPU="$gpu" MODELS=2 SAME_SEED=1 SAVE_EVERY=250 REPEAT=0 \
            GAE_LAMBDAS=0.50,0.97 bash cuda/run.sh 1000 "$seed" >"$log" 2>&1
        out=$(head -1 "$log")
        test -s "$out/state.bin.0" && test -s "$out/state.bin.1" || exit 1
        echo "$out $gpu" >"$root/done-$seed.tmp"
        mv "$root/done-$seed.tmp" "$root/done-$seed"
        echo "$(date -Is) done $gpu $seed" >>"$root/events"
    ) 8>"$root/seed-$seed.lock"
done
