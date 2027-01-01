# Radeon GPU에서 JAX PPO 실행

RX 9070 계열(gfx1201)의 JAX 학습 환경이다. [WSL2 측정 결과](../docs/results/scratchpad/2026-12-30-jax-rocm-speed.md)를 참고한다. [네이티브 CUDA 학습](../cuda/README.md)은 지원하지 않는다.

Docker와 Buildx, tmux, flock이 필요하다. ROCm과 uv는 이미지에 포함된다. 이미지는 약 23GB다. 빌드와 실행은 같은 호스트에서 한다.

- Linux에서는 amdgpu와 `/dev/kfd`가 필요하다. `ls -l /dev/dri/by-path`로 외장 GPU의 render 장치를 확인한다. 기본값은 `/dev/dri/renderD128`이다. 다른 경우 tmux 명령 안에서 `RENDER_DEVICE=/dev/dri/by-path/pci-0000:03:00.0-render bash rocm/run.sh ...`처럼 실제 PCI 주소를 지정한다.
- WSL2에서는 Windows용 AMD 드라이버가 필요하다. `/dev/dxg`가 있으면 빌드와 실행 모두 WSL2 경로를 선택한다.

저장소 루트에서 기본 모델의 100회 업데이트를 검증한다. `--smoke`는 배치와 업데이트 수를 줄이므로 사용하지 않는다.

```bash
bash rocm/build.sh
mkdir -p runs/tmp
sed -e 's/^  total_updates:.*/  total_updates: 100/' -e 's|^  artifact_root: runs$|  artifact_root: runs/tmp|' configs/borealis.yaml >runs/tmp/ppo100.yaml
tmux new-session -d -s rocm-ppo 'bash rocm/run.sh scripts/train.py --config runs/tmp/ppo100.yaml >runs/tmp/rocm-ppo.log 2>&1'
```

## Pure MLP

[Pure 설정](../configs/pure.yaml)은 시드 0, λ 0.60의 PPO1000이다. `network.pure_mlp: true`는 양쪽 좌석의 정책과 가치 추정에 각각 해당 좌석이 볼 수 있는 426개 입력만 사용한다. 점수 차는 완료된 라운드만 합산한다. [CUDA Pure](../cuda/README.md#최소-관측-mlp)와 같은 열에 정보를 배치하고 두 입력을 모두 512열로 맞춘다. 초기화와 체크포인트 형식은 CUDA와 다르다. 재개와 평가에는 같은 네트워크 설정과 JAX 체크포인트를 사용한다.

아래 명령은 100회만 실행하고 평가용 `update0100`과 재개용 `latest`를 저장한다. `MLP_ONLY=1`은 트랜스포머용 HIP 컴파일을 생략한다.

```bash
mkdir -p runs/tmp
sed -e 's/^  total_updates:.*/  total_updates: 100/' -e 's|^  artifact_root: runs$|  artifact_root: runs/tmp|' configs/pure.yaml >runs/tmp/pure100.yaml
tmux new-session -d -s pure100 'MLP_ONLY=1 bash rocm/run.sh scripts/train.py --config runs/tmp/pure100.yaml --snapshots 100 >runs/tmp/pure100.log 2>&1'
```

## 공통 실행과 평가

`run.sh`는 `.compute.lock`을 잡고 인자로 받은 Python 스크립트를 실행한다. 저장소는 읽기 전용이며 `runs/`에만 쓸 수 있다. 결과 위치는 설정의 `run.artifact_root`를 따른다. 임시 실험은 이 값을 `runs/tmp`로 바꾼 설정을 사용한다.

```bash
tmux new-session -d -s rocm-eval 'bash rocm/run.sh scripts/train.py --eval runs/A/latest runs/B/latest >runs/tmp/rocm-eval.log 2>&1'
```

`XLA_FLAGS`를 지정하면 기본 옵션 전체를 대체한다. `uv.lock`의 JAX를 올릴 때는 Dockerfile의 `jax-rocm7-plugin`도 같은 버전으로 맞추고 이미지를 다시 빌드한다.

시작할 때 나오는 `/sys/class/kfd`, `rocm_smi`, PCIe 대역폭 경고는 WSL2에서 정상이다.
