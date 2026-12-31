#!/bin/bash
# Seeds 6-10 of docs/plans/one-sided-extra-seeds.md. RTX 3060 Ti only.
# Prepare in the repository, then run train and score inside the source copy, in tmux.
set -euo pipefail
cd "$(dirname "$0")/../.."
command=${1:?prepare, train, arena, repeat, score or final}
root=${2:?runs/tmp directory}
[[ $root == runs/tmp/* ]]
read -ra seeds <<<"${SEEDS:-6 7 8 9 10}"
archs=(concat standard card mean others)
updates=${UPDATES:-1000}
save=$((updates / 4))
gpu=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e
envdir=${JAX_ENV_DIR:-runs/tmp/scratch-ppo1000-HFdJMP}

train_one() { # job directory, seed, architecture
  local job=$1 seed=$2 arch=$3 args=() rc=0 out
  mkdir "$job"
  case "$arch" in
    standard) ;;
    card) args=(CARD_HEAD=1) ;;
    mean) args=(DEEP_SETS=3) ;;
    concat) args=(DEEP_SETS=6 SETS_CHECK_DX=1) ;;
    others) args=(DEEP_SETS=7) ;;
  esac
  echo 3060 >"$job/gpu"
  echo "$(date -Is) $seed $arch"
  env TRAIN_GPU=3060 LC_RUN_TOKEN="extra-$seed-$arch-$$" REPEAT=0 SAVE_EVERY="$save" \
    GAE_LAMBDAS=0.60 PPO_GAMMA=1 SETS_KERNEL=reference "${args[@]}" \
    bash cuda/run.sh "$updates" "$seed" >"$job/train.log" 2>&1 || rc=$?
  echo "$rc" >"$job/exit"
  out=$(head -1 "$job/train.log")
  [[ $out == runs/tmp/cuda-* ]]
  ln -sr "$out" "$job/run"
  for suffix in ".update$save" ".update$((2 * save))" ".update$((3 * save))" ''; do
    test -s "$out/state.bin$suffix"
  done
  # Only the decoder check may fail and still leave a complete run.
  if ((rc)); then grep 'sets.dx mismatch' "$job/train.log"; fi
  touch "$job/ready"
}

python_box() { # extra docker flags, then --, then the module arguments
  local flags=()
  while [[ $1 != -- ]]; do flags+=("$1"); shift; done
  shift
  docker run --rm --network none --user "$(id -u):$(id -g)" "${flags[@]}" \
    -v "$HOME/.local/share/uv/python:/opt/python:ro" -v "$(which uv):/usr/local/bin/uv:ro" \
    -v "$PWD:/work:ro" -v "$(realpath "$envdir/venv"):/out/venv:ro" \
    -v "$PWD/$root:/work/$root" -w /work -e HOME=/tmp -e PYTHONPATH=/work/src:/work \
    -e TZ=Asia/Seoul "$(cat "$envdir/image")" \
    nice -n 19 uv run --offline --no-project --python /out/venv/bin/python \
    python -u -m scripts.past.one_sided_extra "$@"
}

arena() { # one seed against V4 under the same GPU lock
  exec 9>.compute.gpu0.lock
  flock 9
  python_box --gpus "device=$gpu" -e JAX_PLATFORMS=cuda -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
    -- arena --root "$root" --seeds "$1"
  exec 9>&-
}

cpu_box() {
  python_box --cpus 4 --cpu-shares 128 -e JAX_PLATFORMS=cpu -e OPENBLAS_NUM_THREADS=2 "$@"
}

case "$command" in
  prepare)
    mkdir "$root"
    cp -r cuda scripts src configs pyproject.toml "$root/"
    ln .compute.gpu0.lock "$root/.compute.gpu0.lock"
    mkdir -p "$root/runs/tmp/lc-v1/test" "$root/runs/tmp/extra"
    ln -s "$(realpath "$envdir")" "$root/$envdir"
    cp runs/tmp/lc-v1/test/{inputs.npz,cases.npz,manifest.json} "$root/runs/tmp/lc-v1/test/"
    cp -r runs/tmp/one-sided/{confirm,stay} "$root/runs/tmp/extra/"
    git rev-parse HEAD >"$root/source"
    sha256sum cuda/* scripts/one_sided_* scripts/past/one_sided_* >>"$root/source" 2>/dev/null || true
    ;;
  train)
    mkdir -p "$root"
    for seed in "${seeds[@]}"; do
      for arch in "${archs[@]}"; do train_one "$root/s$seed-$arch" "$seed" "$arch"; done
      arena "$seed"
      touch "$root/s$seed.done"
    done
    ;;
  arena) for seed in "${seeds[@]}"; do arena "$seed"; done ;;
  repeat) # Reproducibility of the first seed, after every planned run
    seed=${seeds[0]}
    mkdir "$root/repeat"
    for arch in "${archs[@]}"; do
      train_one "$root/repeat/s$seed-$arch" "$seed" "$arch"
      for suffix in ".update$save" ".update$((2 * save))" ".update$((3 * save))" ''; do
        same=0
        cmp "$root/s$seed-$arch/run/state.bin$suffix" \
          "$root/repeat/s$seed-$arch/run/state.bin$suffix" || same=1
        echo "$seed,$arch,${suffix:-final},$same" >>"$root/repeat/cmp.csv"
      done
    done
    ;;
  score)
    done_seeds=()
    for seed in "${seeds[@]}"; do
      while [[ ! -f $root/s$seed.done ]]; do sleep 10; done
      done_seeds+=("$seed")
      echo "$(date -Is) scoring $seed"
      cpu_box -- infer --root "$root" --seeds "$seed"
      cpu_box -- score --root "$root" --seeds "${done_seeds[@]}"
    done
    ;;
  final) # Adds the finished RTX 3090 runs, read only
    six=$(realpath "${SIX:?runs/tmp directory of the six-way experiment}")
    cpu_box -v "$six:/six:ro" -- infer --root "$root" --seeds "${seeds[@]}" --six /six/six
    cpu_box -v "$six:/six:ro" -- score --root "$root" --seeds "${seeds[@]}" --six /six/six
    ;;
  *) exit 2 ;;
esac
