#!/bin/bash
# Grade each completed policy on the CPU while the GPUs continue training.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=${1:?runs/tmp directory}
[[ $root == runs/tmp/* ]]
export STRATEGY_ROOT="$root/strategy"
testdir="$STRATEGY_ROOT/test"
mkdir -p "$testdir"
cp "${BENCH_BANK:-runs/tmp/lc-v1/test}"/{inputs.npz,cases.npz,natural.npz,manifest.json} "$testdir/"
while true; do
  for gpu in 3090 3060; do
    for path in "$root/$gpu"/[68]0-[0-9]*; do
      [[ -L $path ]] || continue
      model="$gpu-${path##*/}"
      if [[ -f "$testdir/report-$model.json" ]]; then continue; fi
      bash scripts/strategy_bench.sh infer --split test --model "$model" --checkpoint "$path/state.bin"
      bash scripts/strategy_bench.sh score --split test --model "$model"
    done
  done
  if [[ -f "$root/3090/done" && -f "$root/3060/done" ]]; then
    expected=15
    if [[ -f "$root/3090/above" && -f "$root/3060/above" ]]; then expected=10; fi
    if [[ $(find "$testdir" -name 'report-*.json' | wc -l) == "$expected" ]]; then break; fi
  fi
  sleep 5
done
bash scripts/strategy_bench.sh compare --split test
