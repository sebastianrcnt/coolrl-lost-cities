#!/bin/bash
# Run from a host tmux session. Each invocation of run.sh holds the GPU lock.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/tmp
logs=$(mktemp -d runs/tmp/test-resume-XXXXXX)
echo "$logs"
export REPEAT=0 SAVE_EVERY=0

SAVE_EVERY=2 bash cuda/run.sh 5 17 | tee "$logs/full"
full=$(head -1 "$logs/full")
bash cuda/run.sh --resume "$full/state.bin.update2" 3 | tee "$logs/resumed"
resumed=$(head -1 "$logs/resumed")
cmp "$full/state.bin" "$resumed/state.bin"
diff <(tail -3 "$full/run.log" | cut -d' ' -f1-4) <(cut -d' ' -f1-4 "$resumed/run.log")

# A partial snapshot must never fall back to a fresh match.
head -c 64 "$full/state.bin" > "$logs/partial.bin"
if bash cuda/run.sh --resume "$logs/partial.bin" 1 > "$logs/partial" 2>&1; then
  echo "Unexpected success for truncated snapshot" >&2
  exit 1
fi
grep -q "incompatible checkpoint" "$logs/partial"
echo "Exact resume and truncated snapshot checks passed."
