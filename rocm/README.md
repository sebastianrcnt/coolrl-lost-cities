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

### gfx1201의 고정 커널 선택

네이티브 RX 9070 XT에서 위 명령의 `MLP_ONLY=1`을 `PURE_GFX1201=1`로 바꾸면 [고정한 XLA 설정](pure-gfx1201.textproto)을 읽고 HIP 컴파일도 건너뛴다. ROCm 7.2.4, JAX 0.10.2, Pure 512×3 BF16, 512게임 × 256턴, 미니배치 32개에서 검증했다. 다른 모델이나 GPU에는 기본 실행을 사용한다. 부동소수점 계산 순서가 달라지므로 같은 실험에서는 옵션을 유지한다. [속도와 재현성 측정](../docs/results/2027-01-02-ismcts-repro.md)을 참고한다.

## ISMCTS 자가대국

[설정](../configs/ismcts.yaml)은 Pure MLP로 매 수 32회 탐색하며 최대 8수까지 진행한다. 단일 관측자 트리는 자기 차례에 PUCT로 선택하고, 상대 차례에는 가정한 손패에서 상대가 보는 정책으로 샘플링한다. 라운드가 바뀌면 새로 뽑은 다음 판의 가치로 이어 계산한다. 매치 종료 시에는 실제 점수만 쓴다. 학습 목표는 루트 방문 분포에 대한 교차 엔트로피와 양쪽 좌석의 λ 반환값이다. `ismcts.simulations`가 0이거나 생략되면 기존 PPO를 사용한다.

```bash
mkdir -p runs/tmp
tmux new-session -d -s ismcts 'MLP_ONLY=1 bash rocm/run.sh scripts/train.py --config configs/ismcts.yaml >runs/tmp/ismcts.log 2>&1'
```

기본은 새 모델로 100회 학습한다. Pure JAX 체크포인트로 시작하려면 `--resume runs/tmp/이전실행/latest`를 추가한다. `--resume`은 옵티마이저 상태까지 복원하고 새 매치를 시작한다. 중단한 학습은 같은 설정으로 `--continue runs/tmp/이전실행/latest`를 사용한다. `--eval`은 학습한 정책 자체를 평가하며 탐색을 수행하지 않는다.

## 결정론과 검증

`rocm/run.sh`는 XLA 결정론 모드와 `PYTHONHASHSEED=0`을 설정한다. 시드는 YAML의 `run.seed`에 지정한다. 실행 디렉터리의 `runtime.json`에 장치, JAX 버전, XLA 옵션과 재개 출처를 기록한다. 같은 커밋과 실행 조건으로 별도 컨테이너에서 두 번 학습한 뒤 호스트에서 비교한다.

```bash
uv run scripts/check_repro.py runs/tmp/실행A runs/tmp/실행B
uv run scripts/check_repro.py runs/tmp/연속실행 runs/tmp/재개후 --prefix runs/tmp/재개전
```

비교 대상은 시간 외 전체 지표, 최종 가중치, 옵티마이저, RNG, 진행 중인 모든 매치다. 디렉터리 생성 시각이나 Orbax 내부 파일 이름은 비교하지 않는다. 서로 다른 GPU와 라이브러리 버전 사이의 비트 일치는 보장하지 않는다.

## 공통 실행과 평가

`run.sh`는 `.compute.lock`을 잡고 인자로 받은 Python 스크립트를 실행한다. 저장소는 읽기 전용이며 `runs/`에만 쓸 수 있다. 결과 위치는 설정의 `run.artifact_root`를 따른다. 임시 실험은 이 값을 `runs/tmp`로 바꾼 설정을 사용한다.

```bash
tmux new-session -d -s rocm-eval 'bash rocm/run.sh scripts/train.py --eval runs/A/latest runs/B/latest >runs/tmp/rocm-eval.log 2>&1'
```

`XLA_FLAGS`를 지정하면 결정론 플래그 외 기본 옵션을 대체한다. `PURE_GFX1201=1`과 함께 지정할 수 없다. `uv.lock`의 JAX를 올릴 때는 Dockerfile의 `jax-rocm7-plugin`도 같은 버전으로 맞추고 이미지를 다시 빌드한다. 고정 커널 선택도 새 환경에서 다시 측정한다.

시작할 때 나오는 `/sys/class/kfd`, `rocm_smi`, PCIe 대역폭 경고는 WSL2에서 정상이다.
