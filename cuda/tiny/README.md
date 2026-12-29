# tinygrad MLP PPO

[3090 커널별 프로파일링 결과](../../docs/results/scratchpad/2026-12-29-tinygrad-profile.md)

저장소 루트에서 이 서버의 RTX 3090만 사용한다. 기존 Docker 및 NVIDIA Container Toolkit 외에 호스트의 clang, uv 관리 Python 3.11, tmux, flock이 필요하다. 의존성은 실행별로 분리한다.

```bash
tmux new-session -d -s tiny-ppo 'bash cuda/tiny/run.sh --updates 10 --seed 0 --lam 0.60'
```

기본값은 `RENDERER=CUDA`로 CUDA C를 생성해 NVRTC로 컴파일한다. 다음과 같이 직접 PTX를 생성하는 경로도 선택할 수 있다. 두 경로 모두 같은 CUDA 드라이버와 게임 커널을 사용한다. 세 명령은 GPU 잠금을 공유하므로 하나씩 실행한다.

```bash
tmux new-session -d -s tiny-ptx 'RENDERER=PTX bash cuda/tiny/run.sh --updates 3 --seed 0 --lam 0.60'
tmux new-session -d -s tiny-no-tc 'TC=0 bash cuda/tiny/run.sh --updates 3 --seed 0 --lam 0.60'
```

`TC=0`은 tinygrad의 텐서 코어 최적화를 끄는 대조 조건이다. 로그의 `BF16_TC`는 렌더러가 BF16 텐서 코어 연산을 지원하는지 나타낸다. 실제 사용률은 측정하지 않는다. tinygrad 0.15.0의 PTX 렌더러는 BF16 텐서 코어 연산을 지원하지 않는다.

프로파일링은 `tmux new-session -d -s tiny-trace 'PROFILE_PPO=1 RENDERER=PTX bash cuda/tiny/run.sh'`로 실행한다. 이 모드는 시드 0, λ 0.60, 업데이트 3회로 고정하며 마지막 회에만 CUPTI를 켠다. 학습 인자를 받지 않고 단일 실행으로 끝난다. 동일 조건의 기존 3회 학습 파일과 `cmp`로 대조한다. `activity.tsv`에 개별 실행, `kernels.tsv`에 이름별 합계, `ptx/`에 이름별 대표 PTX가 저장된다.

`runs/tmp/tiny-*/run.log`와 `state.bin`이 생성된다. 기본값은 독립 프로세스에서 두 번 학습한 뒤 전체 파일을 비교하는 `REPEAT=1`이다. 재개하려면 같은 시드와 λ를 지정하고 `--resume runs/tmp/tiny-실행ID/state.bin`을 추가한다. 업데이트 수는 추가로 실행할 횟수다. λ는 파일에 저장되지 않는다.

| 구간 | 구현 |
|---|---|
| 게임 진행, 관측, 합법 행동 샘플링, 양쪽 GAE, 셔플, 저장과 복원 | 기존 CUDA 커널과 C++ 코드 |
| 액터 501→512→512→512→96, 특권 정보 크리틱 681→512→512→512→1 | tinygrad CUDA, BF16 행렬곱과 FP32 누산 |
| 마스킹과 PPO 손실, 로짓 및 가치 미분 | tinygrad 자동 미분 |
| MLP 역전파, 전체 기울기 노름 제한 0.5, Adam | tinygrad 텐서 연산, FP32 가중치 및 모멘트 |

한 번에 표준 MLP 한 개를 학습한다. 512게임 × 256턴, 4에폭 × 32미니배치, 학습률 0.0003, PPO 클립 0.2, 엔트로피 계수 0.01을 사용한다. Card Head와 Transformer는 지원하지 않는다. `DEV=CUDA`를 사용하며 직접 작성한 PTX는 없다.

시작할 때 별도 프로세스에서 실제 첫 미니배치의 로짓을 1배와 8배로 바꿔 기존 CUDA 손실 및 출력 기울기와 비교한다. 각 업데이트의 `seconds`에는 자가대국, GAE, 학습, 결과 동기화가 들어간다. 첫 회에는 JIT 준비 시간도 들어간다. Docker 시작, 빌드, 사전 검사, 체크포인트 저장은 제외한다.
