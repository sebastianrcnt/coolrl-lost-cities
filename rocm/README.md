# Radeon GPU에서 JAX PPO 실행

WSL2의 RX 9070 XT에서 확인한 JAX 학습 환경이다. [성능과 검증 결과](../docs/results/scratchpad/2026-12-30-jax-rocm-speed.md)를 함께 기록했다. 네이티브 Linux와 다른 Radeon GPU에서는 시험하지 않았다. [네이티브 CUDA 학습](../cuda/README.md)은 지원하지 않는다.

Windows용 AMD 드라이버, WSL2, Docker, tmux와 flock이 필요하다. 호스트에 ROCm을 설치할 필요는 없다. 이미지는 약 23GB다. 저장소 루트에서 실행한다.

```bash
bash rocm/build.sh
tmux new-session -d -s rocm-ppo 'bash rocm/run.sh scripts/train.py --config configs/borealis.yaml >runs/tmp/rocm-ppo.log 2>&1'
```

`run.sh`는 `.compute.lock`을 잡고 인자로 받은 Python 스크립트를 실행한다. 저장소는 읽기 전용이며 `runs/`에만 쓸 수 있다. 결과 위치는 설정의 `run.artifact_root`를 따른다. 임시 실험은 이 값을 `runs/tmp`로 바꾼 설정을 사용한다.

```bash
tmux new-session -d -s rocm-eval 'bash rocm/run.sh scripts/train.py --eval runs/A/latest runs/B/latest >runs/tmp/rocm-eval.log 2>&1'
```

`XLA_FLAGS`를 지정하면 기본 옵션 전체를 대체한다. `uv.lock`의 JAX를 올릴 때는 Dockerfile의 `jax-rocm7-plugin`도 같은 버전으로 맞추고 이미지를 다시 빌드한다.

시작할 때 나오는 `/sys/class/kfd`, `rocm_smi`, PCIe 대역폭 경고는 WSL2에서 정상이다.
