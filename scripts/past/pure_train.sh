#!/bin/bash
# Run once for each GPU from separate tmux sessions. cuda/run.sh locks the device.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${1:?3090 or 3060}
case $gpu in
  3090) values=(60 97 80);;
  3060) values=(50 70 90);;
  *) exit 2;;
esac
root=${2:-runs/tmp/pured}
seed=${3:-0}
if (( $# > 3 )); then values=("${@:4}"); fi
[[ "$seed" =~ ^[0-9]+$ ]]
[[ "$root" == runs/tmp/* ]]
mkdir -p "$root"
for l in "${values[@]}"; do
  [[ "$l" =~ ^(50|60|70|80|90|97)$ ]]
  log="$root/d$l.log"
  [[ ! -e $log && ! -L $root/d$l ]]
  rc=0
  TRAIN_GPU="$gpu" PURE_MLP=1 REPEAT=1 SAVE_EVERY=250 GAE_LAMBDAS="0.$l" \
    bash cuda/run.sh 1000 "$seed" >"$log" 2>&1 || rc=$?
  dest=$(head -1 "$log")
  test -s "$dest/state.bin" && test -s "$dest/repeat.bin" || exit 1
  ln -sr "$dest" "$root/d$l"
  echo "$rc" > "$root/d$l.status"
  if [[ $rc != 0 ]]; then echo "Check repeat mismatch in $log" >&2; fi
done
touch "$root/$gpu.done"
