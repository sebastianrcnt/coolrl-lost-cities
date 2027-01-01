# 최소 관측 PPO와 전략 평가 사용법

[통합 평가 가이드](evaluation.md)에 지표의 단위와 분모, 결과 비교 기준을 정리했다.

이 도구는 학습이 진행되면서 모델이 어떤 행동을 익혔는지 살펴본다. 게임마다 이길 확률, 확정적으로 놓친 점수, 정답이 하나로 정해지지 않는 행동 성향을 각각 기록한다. 사람과의 대전이나 참가자 모집은 수행하지 않는다.

## 실행

[실행 환경](run.md)과 [학습 설정](../cuda/README.md)을 준비한다. 평가는 기존 GAE 스크립트와 같은 Docker 내 JAX 환경을 쓴다. `JAX_ENV_DIR`은 `image` 파일과 `venv`가 있는 로컬 폴더다. 기본 경로는 `runs/tmp/scratch-ppo1000-HFdJMP`다. 학습 스크립트는 같은 폴더에 기존 실행이 있으면 멈춘다.

```bash
tmux new-session -d -s pure3090 'bash scripts/past/pure_train.sh 3090'
tmux new-session -d -s pure3060 'bash scripts/past/pure_train.sh 3060'
# 두 작업 종료 후
tmux new-session -d -s pure-suite 'bash scripts/past/pure_suite.sh'
```

평가만 반복할 때는 아래 단계를 선택해서 실행할 수 있다. 예를 들어 국면을 모은 뒤 `infer --lambdas 60 --updates 1000`과 `bash scripts/strategy_score.sh --lambdas 60 --updates 1000`을 실행하면 해당 모델의 고정 국면 평가만 수행한다.

| 명령 | 평가 범위 | 결과 경로 |
|---|---|---|
| `bash scripts/strategy_data.sh collect` | V4끼리의 실제 수순에서 현재 플레이어가 볼 수 있는 정보 수집 | positions.npz |
| `bash scripts/strategy_data.sh infer` | 24개 체크포인트에 같은 관측과 합법 수 적용 | d*-*.npy |
| `bash scripts/strategy_score.sh` | 종반 정답과 일반적인 행동 성향, V4와 균등 선택 포함 | scores/ |
| `bash scripts/strategy_score.sh --ending-exercise runs/tmp/pured` | 위 평가에 더해 자연 국면에서 모든 정책이 덱을 뽑아 끝낼 때의 손실 | scores/ending.csv |
| `bash scripts/strategy_score.sh --fixtures` | 투자 배수, 8장 보너스, 신규 개설 등 종반 계산 | fixtures/fixtures.csv |
| `bash scripts/strategy_score.sh --quiz` | 위 종반 문제 중 24개로 사람도 풀 수 있는 연습지 생성 | fixtures/quiz.html |
| `bash scripts/strategy_score.sh --pairs` | 손패별 첫 수와 같은 손패의 마지막 수 비교 | pairs/ |
| `bash scripts/strategy_score.sh --tempo --output runs/tmp/strategy-d/tempo-pairs.csv --denial-output runs/tmp/strategy-d/denial-pairs.csv` | 이전 라운드 점수 차와 상대 원정 최고 숫자에 대한 반응 | tempo-pairs.csv, denial-pairs.csv |
| `bash scripts/strategy_score.sh --pace` | 체크포인트별 자가대국에서 덱 인출, 라운드 길이와 400수 도달 빈도 | pace/ |
| `bash scripts/pure_arena.sh runs/tmp/pured` | V4·V5 각각 1,024경기, GPU 잠금 사용 | runs/tmp/pured/arena/ |

마지막 행을 제외한 경로는 모두 `runs/tmp/strategy-d/` 기준이다. 학습 실행 파일과 모델은 Git에 포함하지 않는다. JSON의 해시는 국면과 확률 파일이 섞이지 않았는지 확인하는 데 쓴다.

결과 폴더에 모은 CSV로 오프라인 비교표를 다시 만들 수 있다. 이때 24개 모델의 원본·재실행·고정 국면·대전 해시를 대조하고 대전 수를 확인한다.

```bash
uv run python scripts/past/strategy_dashboard.py docs/results/scratchpad/2026-12-30-pure-strategy \
  docs/results/scratchpad/2026-12-30-pure-arena/matches.csv
```

## 학습 시드 1~4 추가

첫 실행에서 생성한 `runs/tmp/strategy-d/positions.npz`와 `positions.json`을 그대로 쓴다. 아래 두 학습 세션이 모두 끝난 시드부터 CPU 평가를 시작할 수 있다. 대전은 해당 GPU에서 학습이 끝난 후 실행한다. 원래 시드 0의 집계는 저장소의 2026-12-30 결과 폴더에서 읽는다.

```bash
tmux new-session -d -s d5-3090 'set -e; for s in 1 2 3 4; do bash scripts/past/pure_train.sh 3090 runs/tmp/pure5/s$s "$s" 60 80 97 90; done'
tmux new-session -d -s d5-3060 'set -e; for s in 1 2 3 4; do bash scripts/past/pure_train.sh 3060 runs/tmp/pure5/s$s "$s" 50 70; done'
# 학습 후
for s in 1 2 3 4; do bash scripts/past/pure_seed_suite.sh runs/tmp/pure5/s$s "$s" || break; done
tmux new-session -d -s d5-a 'set -e; for s in 1 3; do TRAIN_GPU=3060 bash scripts/pure_arena.sh runs/tmp/pure5/s$s "$s"; done'
tmux new-session -d -s d5-b 'set -e; for s in 2 4; do TRAIN_GPU=3090 bash scripts/pure_arena.sh runs/tmp/pure5/s$s "$s"; done'
# 모든 평가 후
uv run python -m scripts.past.pure_seed_summary runs/tmp/pure5 runs/tmp/pure5/report
```

## 해석할 때

- **확정 점수**는 그 수로 끝나는 선택끼리 비교한다. 버림패를 뽑아 이어가는 수는 별도로 평가한다. 조건부 실수율을 볼 때는 얼마나 자주 끝내는지도 함께 본다. 한 장 남은 최종 라운드의 보장값 차이는 상대가 불리한 응수를 한다는 가정의 하한이다.
- **짝지은 국면**은 같은 손패, 배치, 합법 수 등을 가능한 한 고정한다. 상대가 해당 숫자를 쓸 수 없을 때 그 카드를 더 버리는지 같은 경향은 확인할 수 있다. 내부에서 상대를 명시적으로 모델링하는지는 알 수 없다.
- **종반 연습지**는 인터넷 연결 없이 브라우저에서 연다. 반드시 덱을 뽑는다는 전제 아래 배치만 선택한다. 24문항을 모두 푼 뒤 각 모델의 같은 제약 아래 Top-1과 비교한다. 제한된 연습 문제의 점수로 전체 게임의 인간 수준을 판정하지 않는다.
- **고정 국면**은 V4의 수순이라 모델의 자가대국과 분포가 다르다. 인위적으로 구성한 희귀 국면에서 얻은 오답률은 실전 출현율이 아니다. 동일 모델을 상대하는 경기 수가 많아져도 독립 학습 시드가 늘지는 않는다.
