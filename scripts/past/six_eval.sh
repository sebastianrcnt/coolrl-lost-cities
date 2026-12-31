#!/bin/bash
# Run from tmux alongside six_train.sh. GPU evaluations take the same shared lock.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${1:?runs/tmp directory}
gpu=${2:?GPU}
[[ $root == runs/tmp/* ]]
case $gpu in
  3090) seeds=(1 3 5) ;;
  3090-only) seeds=(1 3 5 2 4); gpu=3090 ;;
  3060) seeds=(2 4) ;;
  cpu)
    export STRATEGY_ROOT="$root/strategy"
    folder="$STRATEGY_ROOT/test"
    mkdir -p "$folder"
    cp "${BENCH_BANK:-runs/tmp/lc-v1/test}"/{inputs.npz,cases.npz,natural.npz,manifest.json} "$folder/"
    while true; do
      done_count=0
      for ready in "$root"/s*-*/ready; do
        [[ -e $ready ]] || continue
        job=${ready%/ready}
        for u in 1000 500 250; do
          model="${job##*/}-$u"
          suffix=.update$u
          if [[ $u == 1000 ]]; then suffix=""; fi
          if [[ ! -s $folder/report-$model.json ]]; then
            bash scripts/strategy_bench.sh infer --split test --model "$model" --checkpoint "$job/run/state.bin$suffix"
            bash scripts/strategy_bench.sh score --split test --model "$model"
          fi
          ((++done_count))
        done
      done
      if [[ $done_count == 90 ]]; then exit 0; fi
      sleep 15
    done ;;
  *) exit 2 ;;
esac
for seed in "${seeds[@]}"; do
  while [[ ! -f $root/s$seed-others/ready ]]; do sleep 5; done
  mkdir -p "$root/s$seed"
  TRAIN_GPU=$gpu ARENA=six bash scripts/pure_arena.sh "$root/s$seed"
done
