#!/usr/bin/env bash
# Run from the repository root inside tmux on the lab server.
set -euo pipefail
: "${TMUX:?start this script inside tmux}"
case "${RENDERER:-CUDA}" in
  CUDA|PTX) device="CUDA:${RENDERER:-CUDA}" ;;
  *) echo "RENDERER must be CUDA or PTX" >&2; exit 2 ;;
esac
case "${TC:-1}" in
  0|1) ;;
  *) echo "TC must be 0 or 1" >&2; exit 2 ;;
esac
exec 9>.compute.lock
flock -n 9 || { echo "RTX 3090 is busy" >&2; exit 1; }
mkdir -p runs/tmp
out=$(mktemp -d "$PWD/runs/tmp/tiny-XXXXXXXX")
echo "Output $out"
python=$(realpath "$(uv python find --system --managed-python 3.11)")
uv pip install --python "$python" --target "$out/deps" tinygrad==0.15.0 numpy==2.4.6

# tinygrad compiles host helpers with clang. Mount its non-system dependencies.
clang=$(realpath "$(command -v clang)")
libs=(-v "$clang:/usr/local/bin/clang:ro")
while read -r lib; do
  libs+=(-v "$lib:/usr/lib/x86_64-linux-gnu/${lib##*/}:ro")
done < <(ldd "$clang" | awk '/=> \// && $1 !~ /^(libc\.|libm\.|libstdc|libgcc)/{print $3}')
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --gpus device=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46 \
  "${libs[@]}" -v "$(dirname "$(dirname "$python")"):/opt/python:ro" \
  -v "$(command -v uv):/usr/local/bin/uv:ro" -v "$PWD:/work:ro" -v "$out:/out" \
  -w /work -e HOME=/out -e PYTHONPATH=/out/deps:/work -e DEV="$device" -e TC="${TC:-1}" \
  -e CUDA_PATH=/usr/local/cuda -e LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib64 \
  -e PROFILE_PPO="${PROFILE_PPO:-0}" -e REPEAT="${REPEAT:-1}" --entrypoint bash nvidia/cuda:13.0.1-devel-ubuntu24.04 \
  -ec '
    echo "DEV=$DEV TC=$TC"
    nvcc -O3 -arch=sm_86 -std=c++17 -Xcompiler -fPIC --shared cuda/tiny/bridge.cu \
      -o /out/bridge.so -lcublas -lcublasLt
    run_python() { uv run --no-project --offline --python /opt/python/bin/python3.11 python -u "$@"; }
    if [[ $PROFILE_PPO == 1 ]]; then
      [[ $# == 0 ]] || { echo "Profiling uses fixed benchmark arguments"; exit 2; }
      g++ -O2 -shared -fPIC -I/usr/local/cuda/include cuda/tiny/activity.cpp \
        -L/usr/local/cuda/lib64 -lcupti -o /out/activity.so
      run_python cuda/tiny/profile_ppo.py
      exit
    fi
    run_python cuda/tiny/check.py
    run_python cuda/tiny/train.py "$@" --output /out/state.bin
    if [[ $REPEAT == 1 ]]; then
      run_python cuda/tiny/train.py "$@" --output /out/repeat.bin
      cmp /out/state.bin /out/repeat.bin
      echo "Identical checkpoints"
    fi
  ' bash "$@" 2>&1 | tee "$out/run.log"
