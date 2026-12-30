#!/bin/bash
# Run in tmux. One GPU, one checkpoint, identical starting optimizer and games.
set -euo pipefail
cd "$(dirname "$0")/.."
file=${1:?native Deep Sets state.bin}
steps=${2:-12}
[[ $steps =~ ^[0-9]+$ && $steps -ge 6 && -f $file ]] || exit 2
export DEEP_SETS=${DEEP_SETS:-4} GAE_LAMBDAS=${GAE_LAMBDAS:-0.60} REPEAT=1 PROFILE_PPO=1
[[ $DEEP_SETS =~ ^[1-6]$ ]] || exit 2
mkdir -p runs/tmp
root=$(mktemp -d runs/tmp/sets-profile-XXXXXX)
echo "$root"
sha256sum "$file" >"$root/checkpoint.txt"
if [[ $DEEP_SETS == 4 || $DEEP_SETS == 2 ]]; then
  modes=(reference split bf16 fast)
else
  modes=(reference bf16)
fi
status=0
for kernel in "${modes[@]}"; do
  export SETS_KERNEL=$kernel
  echo "$kernel"
  bash cuda/run.sh --resume "$file" "$steps" 0 >"$root/$kernel.log" 2>&1
  if ! bash cuda/check_sets.sh "$file" >"$root/$kernel.check" 2>&1; then
    echo "$kernel failed verification; inspect $root/$kernel.check" >&2
    status=1
  fi
done
uv run python cuda/profile_sets.py "$root"
exit "$status"
