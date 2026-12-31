#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=""
input=""
if [[ ${1:-} == --resume || ${1:-} == --warm-start ]]; then
  mode=$1
  input=${2:?checkpoint path required}
  [[ -f "$input" ]] || { echo "Missing checkpoint: $input" >&2; exit 2; }
  shift 2
fi
models=${MODELS:-1}
card=${CARD_HEAD:-0}
card_input=${CARD_INPUT:-0}
bidi=${BIDI:-off}
card_id=${CARD_ID:-0}
pure=${PURE_MLP:-0}
sets=${DEEP_SETS:-0}
source cuda/sets_flags.sh
check_dx=${SETS_CHECK_DX:-0}
if [[ ! "$check_dx" =~ ^[01]$ || ( $check_dx == 1 && ( $sets != 6 || $sets_kernel != 0 ) ) ]]; then
  echo "SETS_CHECK_DX=1 requires DEEP_SETS=6 SETS_KERNEL=reference" >&2
  exit 2
fi
if [[ ! "$pure" =~ ^[01]$ || ( $pure == 1 && ( $card != 0 || $card_input != 0 || $card_id != 0 || $bidi != off || $mode == --warm-start ) ) ]]; then
  echo "PURE_MLP=1 requires plain MLP and a fresh run or --resume." >&2
  exit 2
fi
if [[ ! "$card_id" =~ ^[01]$ || ( $card_id == 1 && ( $card != 0 || $card_input != 0 || $bidi != off ) ) ]]; then
  echo "CARD_ID=1 requires CARD_HEAD=0, CARD_INPUT=0 and BIDI=off." >&2
  exit 2
fi
if [[ ! "$card_input" =~ ^[01]$ || ( $card_input == 1 && ( $card != 0 || $bidi != off ) ) ]]; then
  echo "CARD_INPUT=1 requires CARD_HEAD=0 and BIDI=off." >&2
  exit 2
fi
restarts=${RESTARTS:-0}
if [[ ! "$restarts" =~ ^[01]$ || ( $restarts == 1 && ( $models != 1 || $bidi != off || $card != 0 || $card_input != 0 || $card_id != 0 || $mode == --warm-start ) ) ]]; then
  echo "RESTARTS=1 requires a single standard MLP, fresh or resumed." >&2
  exit 2
fi
source cuda/bidi_flags.sh
case "$bidi" in
  off) ;;
  original|fused)
    if [[ "$card" != 0 || "$models" != 1 || "$mode" == --warm-start ]]; then
      echo "BIDI requires CARD_HEAD=0, MODELS=1 and a fresh run or --resume." >&2
      exit 2
    fi ;;
  *) echo "BIDI must be off, original or fused" >&2; exit 2 ;;
esac
[[ "$card" =~ ^[0-7]$ ]] || { echo "CARD_HEAD must be 0 through 7" >&2; exit 2; }
if [[ "$card" == 5 && "$mode" == --warm-start ]]; then
  echo "Split policies require a typed checkpoint. Use --resume." >&2
  exit 2
fi
[[ "$models" =~ ^[1-8]$ ]] || { echo "MODELS must be 1..8" >&2; exit 2; }
if [[ $models != 1 && ( -n $mode || ${TRACE:-0} == 1 ) ]]; then
  echo "Use MODELS=1 for trace, resume or warm-start." >&2
  exit 2
fi
limits=${OPENING_LIMITS:-}
if [[ -n "$limits" ]]; then
  if [[ ! "$limits" =~ ^[1-5](,[1-5])*$ || $bidi != off || $card != 0 || $card_input != 0 || $card_id != 0 || $restarts != 0 || $mode == --warm-start ]]; then
    echo "OPENING_LIMITS requires a standard MLP and a list of integers 1..5" >&2
    exit 2
  fi
  IFS=, read -ra values <<< "$limits"
  [[ ${#values[@]} == "$models" ]] || { echo "One opening limit per model required" >&2; exit 2; }
fi
penalties=${OPENING_PENALTIES:-}
finish=${BEST_FINISH:-0}
if [[ ! "$finish" =~ ^[01]$ || ( $finish == 1 && ( -n "$limits" || -n "$penalties" || $bidi != off || $card != 0 || $card_input != 0 || $card_id != 0 || $restarts != 0 ) ) ]]; then
  echo "BEST_FINISH must be 0 or 1 and requires unrestricted standard MLP training" >&2
  exit 2
fi
fade=${PENALTY_FADE:-0}
if [[ ! "$fade" =~ ^[01]$ || ( $fade == 1 && -z $penalties ) ]]; then
  echo "PENALTY_FADE must be 0 or 1 and requires OPENING_PENALTIES when enabled" >&2
  exit 2
fi
if [[ -n "$penalties" && ( -n "$limits" || $bidi != off || $card != 0 || $card_input != 0 || $card_id != 0 || $restarts != 0 || $mode == --warm-start ) ]]; then
  echo "OPENING_PENALTIES requires unrestricted standard MLP training" >&2
  exit 2
fi
if [[ ! "$sets" =~ ^[0-9]$ || ( $sets != 0 && ( $models != 1 || $card != 0 || $card_input != 0 || $card_id != 0 || $pure != 0 || $bidi != off || $restarts != 0 || $finish != 0 || -n "$limits" || -n "$penalties" || $mode == --warm-start ) ) ]]; then
  echo "DEEP_SETS=1..9 requires a single unmodified game with a fresh run or --resume." >&2
  exit 2
fi
case "${TRAIN_GPU:-3090}" in
  3090) gpu=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46; exec 9>.compute.lock ;;
  3060) gpu=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e; exec 9>.compute.gpu0.lock ;;
  *) echo "TRAIN_GPU must be 3090 or 3060" >&2; exit 2 ;;
esac
meta=${META_LAMBDA:-}
if [[ -n "$meta" && ( ! "$meta" =~ ^(global|progress|state)$ || $pure != 1 || $models != 1 || -n $mode || $restarts != 0 || $finish != 0 || -n $limits || -n $penalties || ${TRACE:-0} != 0 ) ]]; then
  echo "META_LAMBDA requires global, progress or state and one fresh unrestricted Pure MLP" >&2
  exit 2
fi
if [[ -n ${LC_RUN_TOKEN:-} ]]; then flock 9; else flock -n 9; fi
mkdir -p runs/tmp
out=$(mktemp -d runs/tmp/cuda-XXXXXX)
echo "$out"
image=nvidia/cuda:13.0.1-devel-ubuntu24.04
key=$({ echo "$check_dx $bonus_weight $sets_kernel $sets $finish ${penalties:+penalized} ${limits:+capped} $restarts $models $card $card_input $card_id $bidi $shape_flags ${TRACE:-0}"; docker image inspect --format '{{.Id}}' "$image"; sha256sum cuda/{run.sh,bidi_flags.sh,*.cu,*.cuh}; } | sha256sum | cut -d' ' -f1)
if [[ ${PROFILE_PPO:-0} == 1 ]]; then
  [[ ${1:-1} -ge 3 ]] || { echo "Profiling requires at least 3 updates"; exit 2; }
  key="$key-cupti-$(sha256sum cuda/tiny/activity.cpp | cut -d' ' -f1)"
fi
cache="runs/tmp/cuda-build-$key-pure$pure"
if [[ -n "$meta" ]]; then cache="$cache-meta"; fi
mkdir -p "$cache"
mount=()
if [[ -n "$input" ]]; then
  mount=(-v "$(realpath "$input"):/input.bin:ro")
  if [[ $restarts == 1 ]]; then
    test -f "$input.bank"
    mount+=(-v "$(realpath "$input.bank"):/input.bin.bank:ro")
  fi
fi
if [[ -n ${LC_RUN_TOKEN:-} ]]; then mount+=(--label "lc.run=$LC_RUN_TOKEN"); fi
date +%s.%N > "$out/start"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  "${mount[@]}" -e PPO_MODELS="$models" -e PPO_TRACE="${TRACE:-0}" -e SAVE_EVERY="${SAVE_EVERY:-0}" \
  -e SETS_CHECK_DX="$check_dx" -e SETS_BONUS_WEIGHT="$bonus_weight" -e SETS_KERNEL="$sets_kernel" -e DEEP_SETS="$sets" -e PURE_MLP="$pure" -e PPO_CARD_HEAD="$card" -e BIDI="$bidi" -e SAME_SEED="${SAME_SEED:-0}" -e LEARNING_RATES="${LEARNING_RATES:-}" \
  -e OPENING_PENALTIES="$penalties" -e PENALTY_FADE="$fade" -e BEST_FINISH="$finish" \
  -e OPENING_LIMITS="$limits" -e RESTARTS="$restarts" -e CARD_ID="$card_id" -e META_LAMBDA="$meta" \
  -e ENTROPY_COEFS="${ENTROPY_COEFS:-}" -e GAE_LAMBDAS="${GAE_LAMBDAS:-}" -e PPO_GAMMA="${PPO_GAMMA:-1}" \
  -e SHAPE_FLAGS="$shape_flags" -e CARD_INPUT="$card_input" -e PROFILE_PPO="${PROFILE_PPO:-0}" \
  --gpus "device=$gpu" \
  -v "$PWD:/work:ro" -v "$PWD/$out:/out" -w /work -e HOME=/tmp \
  -v "$PWD/$cache:/build" --entrypoint bash "$image" -ec '
  if [[ ! -x /build/train ]]; then
    flags=()
    if [[ "$SETS_CHECK_DX" == 1 ]]; then flags+=(-DSETS_CHECK_DX); fi
    if [[ "$DEEP_SETS" != 0 ]]; then flags+=(-DSETS_BONUS_WEIGHT="$SETS_BONUS_WEIGHT" -DPPO_SETS="$DEEP_SETS" -DSETS_KERNEL="$SETS_KERNEL"); fi
    if [[ "$PURE_MLP" == 1 ]]; then flags+=(-DPPO_PURE); fi
    if [[ -n "$META_LAMBDA" ]]; then flags+=(-DPPO_META); fi
    if [[ "$PROFILE_PPO" == 1 ]]; then
      flags+=(-DPPO_CUPTI cuda/tiny/activity.cpp -lcupti)
    fi
    if [[ "$BEST_FINISH" == 1 ]]; then flags+=(-DPPO_BEST_FINISH); fi
    if [[ -n "$OPENING_PENALTIES" ]]; then flags+=(-DPPO_OPENING_PENALTY); fi
    if [[ -n "$OPENING_LIMITS" ]]; then flags+=(-DPPO_OPENING_LIMITS); fi
    if [[ "$RESTARTS" == 1 ]]; then flags+=(-DPPO_RESTARTS); fi
    if [[ "$PPO_TRACE" == 1 ]]; then flags+=(-DPPO_TRACE); fi
    if [[ "$CARD_INPUT" == 1 ]]; then flags+=(-DPPO_CARD_INPUT); fi
    if [[ "$CARD_ID" == 1 ]]; then flags+=(-DPPO_CARD_ID); fi
    if [[ "$BIDI" != off ]]; then
      read -ra shape <<< "$SHAPE_FLAGS"
      flags+=(-DPPO_BIDI "${shape[@]}")
    fi
    if [[ "$BIDI" == fused ]]; then flags+=(-DPPO_BIDI_FUSED); fi
    binary=$(mktemp /build/train.XXXXXXXX)
    nvcc -DPPO_MODELS="$PPO_MODELS" -DPPO_CARD_HEAD="$PPO_CARD_HEAD" "${flags[@]}" --default-stream per-thread -O3 -std=c++17 -arch=sm_86 cuda/main.cu -lcublas -lcublasLt -o "$binary"
    chmod 755 "$binary"
    mv "$binary" /build/train
  fi
  cp /build/train /out/train
  if [[ -n "$3" ]]; then /out/train --verify "$3"; fi
  extra=()
  if [[ -n "$5" ]]; then extra=("$5" /input.bin); fi
  /out/train "$1" "$2" /out/state.bin "${extra[@]}" 2> >(tee /out/config.log >&2)
  if [[ "$4" == 1 ]]; then
    unset PROFILE_PPO
    /out/train "$1" "$2" /out/repeat.bin "${extra[@]}"
  fi
' bash "${1:-1}" "${2:-0}" "${3:-}" "${REPEAT:-0}" "$mode" | tee "$out/run.log"
date +%s.%N > "$out/end"
if [[ "$check_dx" == 1 ]] && grep -q 'sets.dx mismatch' "$out/run.log"; then
  echo "F decoder gradient mismatch, see $out/run.log" >&2
  if [[ ${REPEAT:-0} == 1 ]]; then cmp "$out/state.bin" "$out/repeat.bin" || true; fi
  exit 1
fi
if [[ "${REPEAT:-0}" == 1 ]]; then
  result=0
  if [[ -n "$meta" ]]; then cmp "$out/state.bin.lambda.csv" "$out/repeat.bin.lambda.csv" || result=1; fi
  if [[ "${TRACE:-0}" == 1 ]]; then
    uv run python cuda/compare_trace.py "$out/state.bin.trace.tsv" "$out/repeat.bin.trace.tsv" || result=$?
  fi
  for ((i=0; i<models; i++)); do
    suffix=""
    if ((models > 1)); then suffix=".$i"; fi
    if [[ $restarts == 1 ]]; then cmp "$out/state.bin.bank" "$out/repeat.bin.bank" || result=1; fi
    cmp "$out/state.bin$suffix" "$out/repeat.bin$suffix" || result=1
  done
  if ((result == 0)); then echo "Full checkpoints match byte for byte."; fi
  exit "$result"
fi
