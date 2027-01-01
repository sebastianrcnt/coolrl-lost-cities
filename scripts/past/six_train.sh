#!/bin/bash
# One tmux worker per GPU. Never replace a completed or partial trial.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${1:?runs/tmp directory}
gpu=${2:?GPU}
[[ $root == runs/tmp/* ]]
case "$gpu" in
3090) seeds=(1 3 5) ;;
  3090-only) seeds=(1 3 5 2 4); gpu=3090 ;;
3060) seeds=(2 4) ;;
*) exit 2 ;;
esac
for seed in "${seeds[@]}"; do
  for arch in concat pure standard card mean others; do
    job="$root/s$seed-$arch"
    mkdir "$job"
    echo "$gpu" >"$job/gpu"
    args=()
    case "$arch" in
      pure) args=(PURE_MLP=1) ;;
      standard) ;;
      card) args=(CARD_HEAD=1) ;;
      mean) args=(DEEP_SETS=3) ;;
      concat) args=(DEEP_SETS=6 SETS_CHECK_DX=1) ;;
      others) args=(DEEP_SETS=7) ;;
    esac
    echo "$(date -Is) $gpu $seed $arch"
    rc=0
    env TRAIN_GPU="$gpu" LC_RUN_TOKEN="six-$gpu-$seed-$arch-$$" REPEAT=1 SAVE_EVERY=250 \
      GAE_LAMBDAS=0.60 PPO_GAMMA=1 SETS_KERNEL=reference "${args[@]}" \
      bash cuda/run.sh 1000 "$seed" >"$job/train.log" 2>&1 || rc=$?
    echo "$rc" >"$job/exit"
    out=$(head -1 "$job/train.log")
    [[ "$out" == runs/tmp/cuda-* && -s "$out/repeat.bin" ]] || exit 1
    ln -sr "$out" "$job/run"
    for suffix in .update250 .update500 .update750 ''; do
      test -s "$out/state.bin$suffix" && test -s "$out/repeat.bin$suffix" || exit 1
      cmp "$out/state.bin$suffix" "$out/repeat.bin$suffix" || echo "Mismatch $job $suffix"
    done
    if (( rc )); then echo "Check $job/train.log"; fi
    touch "$job/ready"
  done
done
