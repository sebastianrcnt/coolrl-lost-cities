#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${1:?3090 or 3060}
root=${2:?runs/tmp directory}
[[ "$root" == runs/tmp/* ]]
case $gpu in
  3090) jobs=(80-1000 80-995 60-1000 60-995 80-999 60-999 80-990 80-980 80-950 80-900) ;;
  3060) jobs=(60-1000 60-990 60-980 60-950 60-900) ;;
  *) exit 2 ;;
esac
mkdir -p "$root/$gpu"
if [[ ${3:-} == above ]]; then
  lam=80
  if [[ $gpu == 3060 ]]; then lam=60; fi
  control="${GAMMA_BASE:-runs/tmp/gamma-d500}/$gpu/$lam-1000"
  test -s "$control/state.bin"
  ln -srT "$control" "$root/$gpu/$lam-1000"
  jobs=("$lam-1001" "$lam-1002" "$lam-1005" "$lam-1010")
  touch "$root/$gpu/above"
elif [[ -n ${3:-} ]]; then
  exit 2
fi
for job in "${jobs[@]}"; do
  lam=${job%-*}
  g=${job#*-}
  dst="$root/$gpu/$job"
  [[ ! -e "$dst.log" && ! -L "$dst" ]]
  printf -v gamma '%d.%03d' "$((g / 1000))" "$((g % 1000))"
  repeat=1
  if [[ $g == 1000 ]]; then
    gamma=1
    if [[ $gpu == 3090 && -f runs/tmp/pured/d$lam/state.bin.update500 ]]; then repeat=0; fi
  fi
  TRAIN_GPU="$gpu" PPO_GAMMA="$gamma" PURE_MLP=1 GAE_LAMBDAS="0.$lam" REPEAT="$repeat" \
    bash cuda/run.sh 500 0 >"$dst.log" 2>&1
  out=$(head -1 "$dst.log")
  if [[ $repeat == 0 ]]; then
    cmp "$out/state.bin" "runs/tmp/pured/d$lam/state.bin.update500"
  fi
  ln -sr "$out" "$dst"
done
touch "$root/$gpu/done"
