# 실행 가이드

## 학습과 검증

저장소 루트에서 Python 3.11과 uv를 사용한다. CPU 확인용 실행은 기본 모델로 한 번
업데이트하고 `runs/tmp/` 아래에 결과를 저장한다.

```bash
uv sync --locked
uv run ruff check .
uv run pytest -q
uv run python scripts/train.py --smoke
```

[기본 설정](../../../configs/borealis.yaml)은 게임 512개를 동시에 진행해 각각 256턴씩 모은 뒤 학습하는 과정을 1,000회 반복한다. GPU 학습은
GPU별로 잠금을 분리한다. 이 장비의 GPU 1은 .compute.lock, GPU 0은 .compute.gpu0.lock을 사용한다. 장치 번호는 nvidia-smi로 확인한다.

```bash
tmux new -s borealis
CUDA_VISIBLE_DEVICES=1 flock -n .compute.lock uv run --with 'jax[cuda12]' python scripts/train.py
```

각 실행은 `runs/` 아래에 설정(config.json), 지표(metrics.jsonl), 최근 체크포인트(latest)를 남긴다.
기본 학습기는 50회마다 latest를 교체한다. --snapshots 옵션으로 초기값과 중간 모델을 별도로 보존할 수 있다.

## 학습 재개와 비교

A와 B는 같은 구조로 학습한 실제 실행 폴더명으로 바꾼다.

```bash
CUDA_VISIBLE_DEVICES=1 flock -n .compute.lock uv run --with 'jax[cuda12]' python scripts/train.py --resume runs/A/latest
uv run python scripts/train.py --eval runs/A/latest runs/B/latest --matches 4096
```

재개하면 가중치와 옵티마이저를 복원하고 새 환경에서 설정된 횟수만큼 추가 학습한다.
환경과 난수 상태는 복원하지 않는다. 다른 카드 배치로 시작하려면 설정 파일을 복사해
run.seed를 바꾸고 --config로 지정한다. 새 실행의 로그는 업데이트 번호를 0부터 다시 센다.

--eval은 첫 모델 관점으로 4,096가지 카드 배치마다 자리를 바꿔 두 번씩 총 8,192경기를 평가한다.
CLI의 Wilson 구간은 개별 경기를 기준으로 계산한다. 연구용 분석에서는 같은 카드 배치의
두 결과를 묶어 불확실성을 추정한다. [기준선 결과](results/2026-12-17-self-play.md) 참고.

## 2,000회에서 3,000회까지 이어 학습하기

[기본 설정](../../../configs/borealis.yaml)을 복사해 run.seed를 20261218, run.checkpoint_every를 250으로 바꾼다.
아래에서 C는 수정한 설정 파일, A는 새 학습 폴더다. 학습 시점은 재개 후 횟수로 저장하므로 update0250이 누적 2,250회, update1000이 누적 3,000회다.

```bash
export CUDA_VISIBLE_DEVICES=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
start=runs/curve/2026-12-17_214253_continuation/update2000
flock -n .compute.lock uv run --with 'jax[cuda12]' python scripts/train.py \
  --config "$C" --resume "$start" --snapshots 250 500 750 1000
uv run --with 'jax[cuda12]' python scripts/eval_continuation.py \
  --start "$start" --run "$A" --out runs/ppo3000/eval
uv run --with 'jax[cuda12]' python scripts/eval_continuation.py \
  --start "$start" --run "$A" --seed 20270102 --sample-seed 20270103 --out runs/ppo3000/confirm
uv run scripts/plot_continuation.py
```

평가 출력 폴더는 새 경로를 쓴다. 그래프는 위 두 폴더의 results.json을 읽는다.
각 시점에서 Expert v3와 대전한 뒤 마지막 모델을 시작 모델과 직접 대전시킨다.
각 라운드에서 자기 첫 10턴에 숫자 8~10을 원정에 놓은 횟수를 센다.
same_positions는 시작 모델과 Expert v3의 첫 라운드에서 시작 모델이 만난 첫 10턴을 두 모델에 똑같이 보여 준 결과다.
8~10 중 한 장 이상을 놓을 수 있던 턴에 한해 그중 어느 카드든 원정에 놓을 확률을 합산한 뒤 평균한다.

## 웹 정책 변환

체크포인트에서 정책망만 추출한다. 웹에 포함된 ONNX로는 학습을 재개할 수 없다.

```bash
uv run --with onnx python scripts/export_onnx.py --checkpoint runs/A/latest --output runs/A/borealis.onnx
cd web
npm ci
npm test
npm run build
```

변환기는 JAX와 ONNX의 출력과 1순위 행동을 비교한 뒤 ONNX와 JSON을 저장한다.
**--output을 생략하면 웹 원본을 덮어쓴다.** 기준선이 바뀌지 않도록 실험 모델은 별도 경로에 둔다.

## Expert v3 전용 추가 학습과 웹 선택기

PPO 3000의 가중치와 옵티마이저에서 시작한다. 512개 게임에서 PPO의 자리를 절반씩 배정한다.
1회마다 256턴씩 진행한다. PPO가 직접 고른 행동만 정책 학습에 사용하고 상대 턴도 가치 학습과 미래 보상 계산에 포함한다.

```bash
start=runs/ppo3000/2026-12-18_004645_continuation/update1000
export CUDA_VISIBLE_DEVICES=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
flock -n .compute.lock uv run --with 'jax[cuda12]' python scripts/train_expert_response.py \
  --start "$start" --out runs/response-v3/train --updates 1000
uv run --with 'jax[cuda12]' python scripts/eval_continuation.py \
  --start "$start" --run runs/response-v3/train --out runs/response-v3/eval
uv run --with 'jax[cuda12]' python scripts/eval_continuation.py \
  --start "$start" --run runs/response-v3/train --seed 20270104 --sample-seed 20270105 \
  --out runs/response-v3/confirm
```

평가 파일의 3010~4000은 옵티마이저 기준 누적 횟수다. 예를 들어 4000은 PPO 3000에서 Expert v3 상대 학습을 1,000회 더 한 모델이다.
웹에서는 `?bot=ppo3000`과 `?bot=ppo3000-expert3-1000`으로 구분한다.

이 장비에서 실험용 선택지까지 다시 만들려면 runs/ 아래의 학습 기록과 체크포인트가 필요하다.
기본 학습 경로와 Expert v3 전용 최종 모델은 웹에 포함한다. 재학습, 시드·엔트로피 비교, 상대 전용 중간 모델은
web/src/model/local/에 생성한다. 변환기는 실제 게임 상태 128개에서 JAX와 ONNX의 출력과 가능한 행동의 확률을 확인한다.
브라우저는 선택한 모델만 내려받는다.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 uv run --with onnx python scripts/export_web_collection.py
cd web && npm test && npm run build
```

## 자가대국에서 행동 통계 기록하기

학습할 때마다 통계를 metrics.jsonl에 한 줄씩 저장한다. 한 라운드가 여러 학습 구간에 걸쳐 있으면 끝난 구간에서 한 번만 센다. 행동 비율은 해당 구간에서 실제로 진행한 턴만 센다. 여러 구간을 합칠 때는 각 구간의 횟수를 모두 더한 뒤 전체 횟수로 나눈다.
끝난 라운드가 없는 줄에 표시된 0은 비율 계산에서 제외한다.

다음 예시는 저장소 루트에서 실행한다. A를 출력된 실행 폴더명으로 바꾼다.

```bash
CUDA_VISIBLE_DEVICES=1 flock -n .compute.lock uv run --with 'jax[cuda12]' python scripts/train.py \
  --snapshots 0 1 2 5 10 15 20 25 30 40 50 75 100 150 200 250 500 750
mkdir -p runs/A/eval
uv run python scripts/eval_behavior.py --sample-seed 20261220 runs/A/update* runs/A/latest > runs/A/eval/sampled.jsonl
uv run python scripts/replay_limits.py runs/A/latest
uv run scripts/plot_behavior.py --run runs/A --eval-dir runs/A/eval
```

평가에는 기본적으로 같은 512가지 카드 배치를 사용한다. 저장한 모델별로 결과를 JSON 한 줄에 출력한다.
웹과 모든 PPO 학습·평가는 가능한 행동 중 모델이 정한 확률대로 선택한다. 평가에서 난수 시드를 고정하면 결과를 재현할 수 있다. opened_histogram의 인덱스
0~5는 한 사람이 시작한 원정 개수다. forced_rounds는 덱에 카드가 남은 채 400턴 제한에 걸린 라운드 수다. rounds_completed는 끝난 라운드 전체를 센다.
기존 max_steps_rate는 마지막 라운드만 대상으로 한다.

replay_limits.py는 확률대로 선택했을 때 400턴 제한에 걸린 라운드를 다시 재생한다.
마지막에 같은 행동이 세 번 이상 반복되면 주기와 마지막 한 주기의 카드 교환을 보여 준다.
plot_behavior.py는 한글 글꼴이 필요하다. 문서의 그림을 다시 그릴 때 기존 PNG를 교체한다.
기본 학습 그래프는 1,000회 학습 기록과 위의 초기 평가 시점을 사용한다.

## ONNX 모델로 자가대국과 버리기만 하는 상대 평가하기

앞에서 내보낸 ONNX 파일을 사용한다. 각 모델이 자기 자신과 대전한다.
버리기만 하는 상대와도 한 번 더 비교한다. 결과에서 discard가 true이면 버리기만 하는 상대다.
win은 평가 대상 PPO의 승률, no_open은 그쪽이 원정을 하나도 시작하지 않은 라운드 수다.

```bash
JAX_PLATFORMS=cpu uv run --with onnx python scripts/eval_action_choice.py \
  web/public/models/borealis.onnx runs/A/borealis.onnx
```

## 엔트로피 계수 비교하기

기본 설정을 복사해 run.total_updates를 150으로 바꾼다. run.seed는 20260716과 20260717,
ppo.entropy_coef는 0, 0.01, 0.03을 조합한다. 같은 장치에서 한 번에 하나씩 총 여섯 번 학습한다.
아래에서 C는 해당 조합의 설정 파일, A는 실험 모델, B는 같은 시드로 학습한 기본 모델(0.01)의 폴더다.

```bash
CUDA_VISIBLE_DEVICES=0 flock -n .compute.gpu0.lock uv run --with 'jax[cuda12]' python scripts/train.py \
  --config C.yaml --snapshots 0 10 25 50 100
JAX_PLATFORMS=cpu uv run python scripts/train.py --eval runs/A/latest runs/B/latest \
  --matches 1024 --eval-seed 20261221
```

a_mean_lead는 실험 모델의 평균 점수에서 기본 모델의 평균 점수를 뺀 값이다.
a_mean_lead_paired_ci95는 같은 카드 배치에서 자리를 바꿔 얻은 두 점수 차이를 먼저 평균한 뒤,
1,024개 평균값의 표준오차에 1.96을 곱해 구한 95% 신뢰구간이다.

## 낯선 상대와 대전하기

아래 경로는 기준선 실험의 로컬 파일이다. 새 실험에는 비어 있는 출력 경로를 쓴다.
GPU 번호는 CUDA와 nvidia-smi에서 다를 수 있다. 이 장비에서는 3060 Ti의 UUID로 지정한다.
긴 작업은 tmux 세션에서 실행한다.

```bash
export CUDA_VISIBLE_DEVICES=GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
base=runs/2026-12-17_201708_borealis
continuation=runs/curve/2026-12-17_214253_continuation
evaluate_opponents() {
  flock -n .compute.gpu0.lock uv run --with 'jax[cuda12]' python scripts/eval_opponents.py \
    --base "$base" --continuation "$continuation" "$@"
}
evaluate_opponents --early runs/tmp/full --out runs/robust/panel-sample
evaluate_opponents --seed 20261225 --out runs/robust/confirm-sample
evaluate_opponents --seed 20261227 --out runs/robust/control-sample
evaluate_opponents --seed 20261227 --break-after 8 --out runs/robust/deck-sample
JAX_PLATFORMS=cpu uv run python scripts/replay_limits.py "$continuation/update2000" \
  --bot staller --seed 20261224 --matches 128 --examples 2
```

기본 평가는 기존 세 봇을 사용한다. 원정 세 개에 집중하되 개수에 상한을 두지 않는
[Expert](../../../src/lost_cities_jax/expert.py)만 상대하려면 위 함수로 다음 명령을 실행한다.

```bash
evaluate_opponents --bot expert --out runs/robust/expert-sample
```

[확률 선택 평가](results/2026-12-18-sampled.md)은 한 학습 실행의 모든 저장 시점에서 네 봇을 상대한다.
위 장치 설정을 사용하고 출력 경로는 새로 지정한다. 마지막 명령은 기존 학습 모델도 Expert 상대로 확률 선택으로 평가한다.

```bash
flock -n .compute.gpu0.lock uv run --with 'jax[cuda12]' python scripts/eval_opponents.py \
  --series runs/behavior/2026-12-17_224042_behavior --out runs/robust/series-sample
uv run scripts/plot_series.py
evaluate_opponents --early runs/tmp/full --bot expert --out runs/robust/expert-history-sample
```

results.json에는 평균과 95% 구간의 반너비가 들어 있다. 각 npz 파일의 history는 경기별 세 라운드 기록이고,
fields는 각 열의 이름이다. lead는 AI의 경기 총점에서 상대의 총점을 뺀 값이다.
앞 절반과 뒤 절반의 같은 위치에 있는 경기가 자리를 바꾼 한 쌍이다.

## Expert v3 평가

위의 evaluate_opponents 함수와 장치 설정을 사용한다. expert2는 v2, expert3는 v3, expert3_no_delay는 높은 숫자와 간격에 대한 감점만 제거한 대조군이다.
승률은 각 npz의 lead가 음수인 경기의 비율이다. 웹 주소에 `?bot=expert3`을 붙이면 v3와 대전한다.

```bash
for bot in expert2 expert3 expert3_no_delay; do
  evaluate_opponents --bot "$bot" --seed 20261231 --sample-seed 20270101 --out "runs/robust/$bot-final"
done
```

별도 재학습 모델은 base를 runs/behavior/2026-12-17_224042_behavior로 바꾼 뒤 새 출력 경로에 실행하고 1,000회 결과만 사용한다.

## 고정된 상대에게 공격자 학습시키기

위와 같은 장치 설정으로 실행한다. 먼저 --smoke 옵션을 붙여 별도 출력 경로에서 작은 실험으로 검증할 수 있다.
실제 학습량은 공격자가 직접 행동한 턴으로 정한다. 각 모델 폴더의 config.json에 있는 기본 학습 횟수 대신
protocol.json의 budgets와 metrics.jsonl의 total을 확인한다.

```bash
flock -n .compute.gpu0.lock uv run --with 'jax[cuda12]' python scripts/train_attackers.py \
  --panel runs/robust/panel-sample/results.json --out runs/robust/attackers-sample
```

공격자는 매 턴 상대와의 점수 차이가 변한 만큼 보상을 받는다. 상대 차례도 미래 보상 계산에 포함하지만,
공격자가 고른 행동만 행동 선택 학습에 사용한다. results.jsonl에는 평가 시점별 대전 기록이 쌓인다.
고정 상대와 공격자 모두 확률대로 선택한다. 로컬 문서 서버의 기존 공격자 실험 페이지는 변경 전 실행 기록을 표시한다.
