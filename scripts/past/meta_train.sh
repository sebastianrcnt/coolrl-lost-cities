#!/bin/bash
# Run one instance per GPU inside tmux. cuda/run.sh owns the GPU lock.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${1:?3090 or 3060}
root=${2:?runs/tmp directory}
[[ "$root" == runs/tmp/* ]]
case $gpu in
  3090) modes=(global progress) ;;
  3060) modes=(state) ;;
  *) exit 2 ;;
esac
mkdir -p "$root"
for mode in "${modes[@]}"; do
  log="$root/$mode.log"
  [[ ! -e "$log" && ! -L "$root/$mode" ]]
  TRAIN_GPU="$gpu" META_LAMBDA="$mode" PURE_MLP=1 GAE_LAMBDAS=.80 SAVE_EVERY=250 REPEAT=1 \
    bash cuda/run.sh 500 0 >"$log" 2>&1
  out=$(head -1 "$log")
  cmp "$out/state.bin.update250" "$out/repeat.bin.update250"
  ln -sr "$out" "$root/$mode"
done
touch "$root/$gpu.done"
