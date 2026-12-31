# 실험용 C++/CUDA PPO

### 할인율 γ

`PPO_GAMMA`는 한 실행 안의 모든 모델에 적용하며 기본값은 1이다. CUDA 구현에서 허용하는 범위는 0~1.010이다. 1을 넘는 값은 실험용이며 먼 미래의 보상을 증폭한다. 양쪽 플레이어가 두는 수 하나마다 시간 한 단위가 지난다. 각 플레이어의 보상은 그 수에서 생긴 자기 관점 점수 차 변화량을 50으로 나눈 값이다. GAE는 경기 종료에서만 미래 항을 끊고, 라운드 경계는 그대로 넘긴다.

```text
δ[t] = r[t] + γ V[t+1] − V[t]
A[t] = δ[t] + γ λ[t] A[t+1]
target[t] = V[t] + A[t]
```

예를 들어 20수 뒤 보상에 적용되는 할인은 γ의 20제곱이다. λ와 곱해지는 항 외에 다음 가치 예측에도 γ가 적용된다. 할인율은 `config.log`에 기록한다. 기존 체크포인트 형식에는 포함되지 않으므로 이어 학습할 때 다시 지정한다. 대전 점수와 전략 문제의 채점은 그대로 유지한다.

[PPO500 실험 계획](../docs/plans/gamma.md)을 재현할 때는 빈 결과 폴더와 [전략 벤치마크 v1](../docs/strategy-bench.md)의 test 세트를 준비한다. 아래 작업은 GPU별로 학습을 끝낸 뒤 대전 평가를 진행한다. CPU 채점은 학습과 병행한다.

```bash
root=runs/tmp/gamma-d500
for gpu in 3090 3060; do
  tmux new-session -d -s gamma$gpu "bash scripts/past/gamma_train.sh $gpu $root && TRAIN_GPU=$gpu ARENA=gamma bash scripts/pure_arena.sh $root/$gpu 0"
done
tmux new-session -d -s gamma-cpu "bash scripts/past/gamma_strategy.sh $root"
```

`$root/<GPU>/arena/gamma.csv`의 delta 열은 같은 GPU와 λ에서 γ=1.0일 때의 결과를 뺀 값이다. `$root/strategy/test/comparison.md`의 모델 이름은 GPU, λ의 100배, γ의 1,000배 순이다. `bash cuda/check_pure.sh`로 CUDA GAE와 스칼라 기준식을 비교할 수 있다.

[γ > 1 스윕](../docs/plans/gamma-above.md)은 기존 대조군을 재사용한다. 아래 예에서 `GAMMA_BASE`는 직전 스윕의 루트이며 `root`는 새 경로다. 3060 Ti는 λ 0.60, 3090은 λ 0.80을 훈련한다. 두 그룹 모두 3090에서 대전 평가를 실행한다. 결과 디렉터리의 GPU 번호는 훈련 장치를 가리킨다.

```bash
root=runs/tmp/gamma-above500
for gpu in 3090 3060; do
  tmux new-session -d -s above$gpu "GAMMA_BASE=runs/tmp/gamma-d500 bash scripts/past/gamma_train.sh $gpu $root above && TRAIN_GPU=3090 ARENA=gamma bash scripts/pure_arena.sh $root/$gpu 0"
done
tmux new-session -d -s above-cpu "bash scripts/past/gamma_strategy.sh $root"
```

`moves_per_round`는 한 경기에서 양측이 확정한 모든 행동 수를 3으로 나눈 값의 평균이다. `delta_moves`는 같은 배분과 좌석에서 γ 1.000 대비 라운드당 추가 행동 수다.

### GAE λ 자동 조정

[비교 계획](../docs/plans/meta-lambda.md)의 세 방법은 `PURE_MLP=1` 단일 모델의 새 학습에 적용한다. `META_LAMBDA`를 생략하면 기존 고정 λ 경로를 쓴다. 예를 들어 `META_LAMBDA=state GAE_LAMBDAS=.80`은 각 플레이어의 현재 관측으로 λ를 계산하고 초기값을 0.80으로 맞춘다. `global`은 전역 값 하나를, `progress`는 절편과 학습 진행률 계수를 조정한다.

10회마다 같은 상태에서 두 번의 가상 PPO 업데이트를 수행한다. 각 분기는 동결된 직전 모델을 상대로 256개 배분에 대해 좌석을 교환해 총 512경기를 둔다. [메타 학습 코드](meta.cuh)는 두 분기의 평균 점수 차로 로지스틱 계수의 기울기를 추정한다. Adam 상승 단계의 학습률은 0.04다. 그 뒤 원래 학습 상태에서 새 계수로 본 업데이트를 한다. PPO500에는 본 업데이트 500회와 분기 업데이트 100회가 필요하다.

`state.bin.lambda.csv`는 10회 간격으로 본 업데이트에서 수를 둔 플레이어의 λ 평균·최솟값·최댓값, 두 분기의 점수 차, 갱신 후 계수를 기록한다. `config.log`의 gae_lambda는 초기값이다. 추론에는 기존 Pure 체크포인트만 필요하다. 메타 옵티마이저 상태는 저장하지 않으므로 자동 조정 학습은 재개를 지원하지 않는다.

다음은 두 GPU에서 시드 0으로 PPO500까지 학습하고 같은 조건의 기존 고정 λ 모델과 비교하는 절차다. 실행마다 빈 결과 폴더를 지정한다. 고정 모델 경로에는 [Pure 훈련](../scripts/past/pure_train.sh)의 PPO250과 PPO500 중간 파일이 필요하다.

```bash
root=runs/tmp/meta500
mkdir -p "$root"
ln -sr runs/tmp/pured/d60 "$root/d60"
ln -sr runs/tmp/pured/d80 "$root/d80"
tmux new-session -d -s meta3090 "bash scripts/past/meta_train.sh 3090 $root"
tmux new-session -d -s meta3060 "bash scripts/past/meta_train.sh 3060 $root"
# 두 GPU의 반복 검증이 끝난 뒤 실행한다.
test -f "$root/3090.done" && test -f "$root/3060.done" && \
  tmux new-session -d -s meta-eval "TRAIN_GPU=3090 ARENA=meta bash scripts/pure_arena.sh $root 0"
```

결과는 `$root/arena/meta.csv`에 저장된다. `delta80`은 고정 0.80 대비 같은 배분·좌석에서의 점수 차 개선량이다. `delta80_half95`는 배분별 차이를 이용한 근사 95% 구간의 반폭이다.

### 일반 실행

표준 MLP의 [tinygrad 학습 경로](tiny/README.md)도 별도로 제공한다.

[두 백엔드의 CUPTI 프로파일 비교 및 재현 방법](../docs/results/scratchpad/2026-12-29-native-tinygrad-profile.md)

이 저장소 루트에서 실행한다. 호스트에 Docker, NVIDIA Container Toolkit, tmux, flock과 RTX 3090이 필요하다. 스크립트는 이 서버의 3090 UUID와 `.compute.lock`을 사용한다. 빌드와 학습은 CUDA 13.0.1 개발 이미지에서 진행한다. Python은 학습 경로에 없다.

```bash
tmux new-session -d -s native-ppo 'bash cuda/run.sh 100 0'
```

위치 인자는 업데이트 수와 시드다. 생략하면 1회, 시드 0으로 실행한다. 결과는 매번 새 `runs/tmp/cuda-*/`에 저장한다. `run.log`의 seconds는 각 업데이트 시작부터 GPU 동기화까지다. 컨테이너 시작, 컴파일, 초기화, 로그 전송과 파일 저장은 제외한다. last_loss는 해당 업데이트의 마지막 미니배치 평균이다.

Docker 이미지 ID, 실행 스크립트와 CUDA 소스가 같으면 `runs/tmp/cuda-build-*/train`을 재사용한다. 실행 폴더의 `end`와 `start` 차이는 컨테이너 실행과 종료를 포함한 초 단위 경과 시간이다. 최초 빌드나 선택적 검증, 반복 실행도 이 시간에 포함된다.

## 최소 관측 MLP

`PURE_MLP=1`은 양쪽에 각각 자기 관점의 동일한 426개 채널만 제공한다. 카드 위치 420개, 남은 덱, 진행률, 이전 라운드 점수 차, 라운드 원핫을 사용한다. 기존 초기화와 정렬을 유지하기 위해 501/681 입력의 나머지를 0으로 채운다. 상대의 비공개 손패와 덱 정보를 크리틱에서도 제거한다. 저장 형식은 `LCPPO00P`다. 재개할 때도 같은 옵션과 λ를 지정한다.

```bash
tmux new-session -d -s pure3090 'bash scripts/past/pure_train.sh 3090'
tmux new-session -d -s pure3060 'bash scripts/past/pure_train.sh 3060'
# 두 실행이 끝난 뒤 양쪽 첫 층의 Adam 모멘트, 전체 상태와 반복 결과를 비교한다.
uv run python scripts/past/pure_check.py runs/tmp/pured
tmux new-session -d -s purecheck 'bash cuda/check_pure.sh >runs/tmp/purecheck.log 2>&1'
```

[전략 평가 사용법](../docs/strategy.md)에서 대전과 종반 계산, 휴리스틱 진단, 오프라인 퀴즈 실행 방법을 확인할 수 있다. GPU의 규칙 검증기는 별도로 65,536개 국면에서 순차 코드와 워프 병렬 코드의 게임 상태, 손패 순서, 행동 마스크, 관측과 종료 여부를 비교한다.

## 최소 관측 양방향 Transformer

`BIDI=original`은 [PPO1000 비교](../docs/results/scratchpad/2026-12-27-bidi.md)에 사용한 연산 순서다. `BIDI=fused`는 같은 가중치를 읽는 최적화 경로다. 기본값 `off`는 기존 액터를 유지한다. Transformer 액터의 기본 크리틱은 독립 MLP다. Card Head, 여러 모델 일괄 실행, 레거시 가중치 불러오기는 지원하지 않는다.

```bash
tmux new-session -d -s bidi 'BIDI=fused SAVE_EVERY=250 bash cuda/run.sh 1000 0'
# 아래 경로는 위 명령에서 출력된 실제 파일로 교체한다.
tmux new-session -d -s bidi-next 'BIDI=fused SAVE_EVERY=250 bash cuda/run.sh --resume runs/tmp/실행폴더/state.bin 250'
tmux new-session -d -s bidi-check 'bash cuda/check_bidi.sh runs/tmp/실행폴더/state.bin'
```

손패를 카드 번호순으로 앞에 배치한다. 카드 ID와 관측 위치의 조합 420개에 각각 64차원 벡터를 학습한다. 별도 순서 임베딩은 없다. 전역 토큰은 남은 덱 비율, 턴 진행률, 이전 라운드들까지의 누적 점수 차, 라운드 원핫 3개로 만든다. 각 인코더는 4헤드 어텐션과 64 → 64 → 64 ReLU 층을 사용한다. 각 잔차 연결 뒤에 학습 파라미터가 없는 RMSNorm을 적용한다. 두 번째 인코더에서 행동에 영향을 주는 손패 8개만 읽어 카드당 12가지 행동 점수를 출력한다. 패딩 3개는 어텐션에서 가린다.

`LCPPO00D` 형식은 두 경로에서 호환된다. BF16 반올림 차이가 있으므로 같은 학습을 재현할 때는 경로를 유지한다. [검증 스크립트](check_bidi.sh)는 합성 관측 128개로 양쪽 CUDA 경로의 로짓과 전체 액터 가중치 기울기를 [JAX 구현](../src/lost_cities_jax/bidi.py)과 비교한다. 경로를 생략하면 초기 가중치를 검사한다.

[대전 평가](../scripts/past/eval_cuda.py)에서 D와 최소 입력 MLP B(`LCPPO00B`)를 사용할 수 있다. 평가기는 현재 라운드 점수가 섞이지 않도록 454번 특징을 대국 상태의 이전 라운드 누적 점수 차로 교체한다. 예를 들어 JAX 평가 컨테이너에서 다음과 같이 실행한다. 결과 경로는 새 폴더여야 한다.

```bash
uv run python scripts/past/eval_cuda.py runs/tmp/D/state.bin runs/tmp/B/state.bin expert4 --out runs/tmp/bidi-eval
```

### 깊이, 폭, FFN과 반복 실험

아래 옵션은 컴파일할 때 결정되며 `cuda/run.sh`와 `cuda/check_bidi.sh`에서 함께 사용한다. 재개할 때 학습과 같은 옵션을 지정한다. 구조가 다르면 파라미터 수가 같아도 체크포인트를 거부한다.

| 환경 변수 | 기본값 | 의미 |
|---|---:|---|
| BIDI_DEPTH | 2 | 독립적인 블록 수 1~8 |
| BIDI_WIDTH | 64 | 임베딩 차원 64 또는 128. 헤드 차원은 16으로 고정 |
| BIDI_FFN | 64 | 블록 안쪽 FFN 폭 64, 128, 256, 512 |
| BIDI_REPEAT | 1 | 같은 블록 묶음을 실행하는 횟수 1~6 |
| BIDI_VARIABLE | 0 | 1이면 2층, 2회 반복 설정에서 업데이트마다 1~3회로 변경 |
| BIDI_MIX | 0 | 0은 학습형 어텐션, 1은 61개 토큰의 균등 평균, 2는 자기 토큰만 읽는 대조군 |
| BIDI_NORM | 0 | 0은 Post-RMSNorm, 1은 Pre-RMSNorm, 2는 Pre-RMSNorm과 정책 출력 투영 직전 RMSNorm |
| BIDI_STATS | 0 | 1이면 각 블록의 기울기와 가중치 변경량을 표준 오류에 기록 |
| BIDI_CRITIC | mlp | transformer로 지정하면 별도 가중치의 Pre-RMSNorm 크리틱과 독립 클리핑을 사용 |
| BIDI_VALUE_WIDTH | 64 | 독립 Transformer 크리틱의 폭 64 또는 128. 헤드 차원은 16으로 고정 |
| BIDI_VALUE_DEPTH | 1 | 독립 Transformer 크리틱의 블록 수 1~8. 각 블록의 가중치는 독립적 |
| BIDI_SPLIT_CLIP | 0 | MLP 크리틱에서도 1이면 액터와 크리틱 각각의 기울기 노름을 0.5 이하로 제한 |

독립 클리핑은 `BIDI=fused BIDI_DEPTH=1 BIDI_NORM=1`의 기본 폭과 FFN(64)에서 지원한다. `BIDI_STATS=1`을 함께 지정하면 `clip_stats`에 업데이트 번호, 클리핑 직전 액터·크리틱 기울기의 L2 노름, 실제 적용한 액터·크리틱 배율을 순서대로 기록한다. 체크포인트 태그는 분리 클리핑 MLP에 `LCPJ`, Transformer 크리틱에 `LCPK`를 쓴다.

크리틱의 크기를 바꿔도 액터는 1층, 폭 64이고 양쪽 FFN의 중간 차원은 64다. 크리틱은 마지막 블록에서만 전역 토큰 이외의 출력을 생략한다. `LCPK` 헤더의 깊이와 폭은 크리틱 기준이다. 기존 1층·폭 64 파일과 호환되며 재개할 때는 학습 당시와 같은 크기를 지정한다.

독립 Transformer 크리틱은 두 좌석의 관측을 각각 처리한다. 카드별 7개 관측 채널 및 3개 특권 채널은 카드 ID별 투영으로 60개 토큰을 만들고 나머지 81개 특징은 전역 토큰 하나로 투영한다. 이 토큰의 최종 표현을 스칼라 가치로 읽는다. 액터는 특권 입력과 크리틱 가중치를 사용하지 않는다.

```bash
tmux new-session -d -s critic 'BIDI=fused BIDI_DEPTH=1 BIDI_NORM=1 BIDI_CRITIC=transformer BIDI_STATS=1 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
```

Pre-RMSNorm은 각 블록에서 어텐션과 FFN의 입력만 정규화한다. 잔차 합에는 정규화 전 입력을 사용한다. 모든 RMSNorm은 학습 파라미터가 없으며 ε는 1e-5다. Pre 모드는 학습형 어텐션과 고정 반복에서 지원한다. 체크포인트의 첫 네 바이트는 Pre에서 `LCPR`, 최종 정규화를 추가하면 `LCPF`다. 재개할 때는 저장한 정규화 설정을 유지한다.

`BIDI_STATS=1`은 실행 첫 업데이트와 이후 전체 업데이트 번호가 10의 배수일 때 마지막 미니배치를 기록한다. `block_stats` 뒤에 업데이트 번호, 블록 번호(1부터), 클리핑 전 기울기 RMS, 클리핑 후 기울기 RMS, Adam 적용 전후 FP32 가중치 차이의 RMS, 적용 전 가중치 RMS가 순서대로 나온다. 반복 블록은 기울기를 합산한 뒤 측정한다.

가변 학습은 연속 세 업데이트에서 1·2·3회를 한 번씩 사용한다. 업데이트 번호에서 순서를 정해 재개 시에도 동일하게 이어진다. 한 업데이트의 행동 수집과 네 에폭의 PPO 계산은 같은 반복 수를 쓴다. 각 반복 수에 대응하는 CUDA Graph를 별도로 캡처한다. 평가 기본값은 2회다. 학습된 정지 게이트는 없다. 마지막 반복의 마지막 블록에서만 손패 외 토큰의 출력 계산을 생략한다. 공유 가중치의 기울기는 모든 실행에서 합산한 뒤 Adam을 한 번 적용한다.

```bash
tmux new-session -d -s four 'BIDI=fused BIDI_DEPTH=4 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
tmux new-session -d -s loop 'BIDI=fused BIDI_DEPTH=2 BIDI_REPEAT=2 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
tmux new-session -d -s variable 'BIDI=fused BIDI_REPEAT=2 BIDI_VARIABLE=1 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
```

각 예시는 한 번에 하나씩 실행한다. 고정 구조의 새 헤더는 `LCPT`, 가변 구조는 `LCPV`로 시작하며 뒤에 독립 층 수, 기본 반복 수, 폭/16, FFN/16을 한 바이트씩 저장한다. 기본 2층은 기존 `LCPPO00D`를 유지한다. GPU 메모리 사용량은 최대로 펼친 층 수에 따라 증가한다. 폭 64의 최적화 경로는 FFN 출력을 64채널 단위로 나눠 Tensor Core에서 계산하고 FP32 누적 후 변환한다. 폭 128에서는 같은 어텐션 커널을 헤드 8개로 실행하고 FFN의 행렬곱은 cuBLAS로 처리한다.

균등 평균과 자기 토큰 대조군은 각각 `LCPU`와 `LCPI`를 헤더로 사용한다. 가변 반복과는 함께 지정하지 않는다. Q와 K는 체크포인트 배치를 맞추기 위해 유지하며 이 두 행렬에는 학습 신호가 전달되지 않는다. V와 출력 투영, FFN은 모두 학습한다. 자기 토큰만 사용하는 모델도 합법 행동 마스크와 손패 전체에 걸친 마지막 softmax를 사용한다.

## 경기 종료 수 보정

`BEST_FINISH=1`은 마지막 라운드에서 이번 행동으로 경기가 끝날 때만 가장 높은 즉시 점수를 주는 합법 수로 바꾼다. 남은 덱 한 장을 뽑겠다고 제안했거나 해당 라운드가 400번째 수에 도달했을 때다. 득점이 같으면 카드 ID가 작은 숫자 카드를 우선하고 양의 득점이 없으면 첫 슬롯 카드를 버린다. 모두 덱에서 뽑는다.

```bash
tmux new-session -d -s finish 'BEST_FINISH=1 SAVE_EVERY=500 REPEAT=1 bash cuda/run.sh --resume runs/tmp/실행폴더/state.bin 9000'
```

기본값은 0이다. 원정 상한, 별도 페널티, 중간 상태 재시작을 끈 기본 MLP에서만 지원한다. PPO에는 원래 제안한 행동과 그 로그 확률을 기록하며 환경에는 변환한 수를 실행한다. 이 옵션은 체크포인트에 저장되지 않는다. 재개 시 다시 지정한다. JAX 평가에서 같은 보정을 사용하려면 `lost_cities_jax.finish.finish`를 적용한다. `review_endgame`은 덱 두 장에서의 선택까지 다루는 별도 평가용 정책이다.

`cuda/check_finish.cu`는 합법 수를 직접 시뮬레이션한 점수와 CUDA의 선택을 비교한다. [측정 방법과 검증 결과](../docs/results/scratchpad/2026-12-28-endgame-eval.md)를 참고한다.

## 라운드별 개설 상한

`OPENING_LIMITS`는 기본 MLP에 모델별 고정 상한 1~5개를 적용한다. 양쪽 플레이어는 각각 자신의 상한을 적용받고 다음 라운드가 시작되면 다시 0개부터 센다. 투자 카드만 놓여 있어도 이미 개설된 원정이다. 상한에 도달하면 미개설 색상에 카드를 내는 행동만 마스킹한다. 상한까지 반드시 개설할 필요는 없다. 기본값과 5는 모두 무제한이다.

```bash
tmux new-session -d -s caps3090 'MODELS=3 SAME_SEED=1 OPENING_LIMITS=2,3,4 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
tmux new-session -d -s caps3060 'TRAIN_GPU=3060 OPENING_LIMITS=1 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
tmux new-session -d -s cap3next 'OPENING_LIMITS=3 bash cuda/run.sh --resume runs/tmp/실행폴더/state.bin.1 250'
```

`TRAIN_GPU=3060`은 이 서버의 RTX 3060 Ti UUID와 전용 잠금 파일을 사용한다. 기본값은 3090이다. 상한은 모델 입력이나 체크포인트에 포함되지 않으므로 재개 또는 평가 시 config.log의 모델 번호와 상한을 확인하고 같은 값을 지정한다. JAX 평가는 `opening_arena.paired`의 cap과 other_cap에 각자의 상한을 전달한다.

## 원정 개설 페널티

표준 MLP에서 `OPENING_PENALTIES`에 모델별로 음이 아닌 계수를 지정한다. 새 원정을 여는 행동의 학습 보상에서 현재 라운드에 본인이 이미 연 원정 수의 제곱에 계수를 곱한 점수를 뺀다. 상대 보상에는 반대 부호로 반영한다. 계수가 1이면 개설 순서대로 0, 1, 4, 9, 16점이며 기존 점수 차와 함께 50으로 나눈다. 투자 카드로 열어도 적용한다. 실제 점수, 선공, 합법 행동, 관측과 평가 규칙은 그대로다.

`PENALTY_FADE=1`은 누적 업데이트 500까지 지정한 계수를 유지하고 501부터 선형 감쇠하여 750부터 0을 적용한다. 기본은 고정 계수다. 계수와 감쇠 설정은 체크포인트에 저장되지 않으므로 재개할 때 다시 지정한다. 실행 폴더의 config.log에서 적용 계수를 확인할 수 있다.

```bash
tmux new-session -d -s penalty 'MODELS=2 SAME_SEED=1 OPENING_PENALTIES=0.5,1 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
tmux new-session -d -s fade 'OPENING_PENALTIES=1 PENALTY_FADE=1 SAVE_EVERY=250 bash cuda/run.sh --resume runs/tmp/실행폴더/state.bin.update500.1 500'
```

## 자가대국 중간 상태 재시작

`RESTARTS=1`은 모델 하나로 표준 MLP를 학습할 때만 지원한다. 460개 환경에서 진행 중인 판을 수집한다. 각 스텝에 32개 환경을 순환 조회하고, 남은 덱 구간(21~30, 11~20, 6~10, 1~5장)과 현재 행동자의 개설 수(0~5개)의 조합별로 최대 한 상태씩 최근 512개를 보관한다.

나머지 52개 환경은 첫 경기를 정상 시작하고 덱 구간별로 13개씩 배정된다. 3라운드 경기가 끝나면 해당 구간의 비어 있지 않은 개설 수 중 하나를 균등 추출하고 그 안에서 한 상태를 균등 추출한다. 구간이 비어 있으면 정상 시작한다. 덱, 손패, 공개 정보, 점수와 라운드는 복원하고 난수는 받는 환경의 스트림을 계속 쓴다. 행동과 보상은 현재 정책으로 새로 생성한다. 희귀 구간에 상태가 몇 개 없으면 같은 판이 자주 재사용될 수 있다.

```bash
tmux new-session -d -s restarts 'RESTARTS=1 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
tmux new-session -d -s restarts-next 'RESTARTS=1 bash cuda/run.sh --resume runs/tmp/실행폴더/state.bin 250'
uv run python cuda/check_restarts.py runs/tmp/실행폴더/state.bin.bank
```

일반 평가에는 모델 파일만 사용한다. 같은 방식으로 재개할 때는 `RESTARTS=1`과 체크포인트 옆의 `.bank` 파일이 모두 필요하다. 옵션 없이 기존 형식으로 재개하면 중간 상태 수집과 재시작이 꺼진다.

## 카드 ID 기준 출력

`CARD_ID=1`은 표준 액터의 마지막 층을 512 → 720으로 바꾼다. 카드 ID별로 12개의 출력을 둔다. 현재 손패에 있는 카드 8장의 출력을 ID 오름차순으로 모아 기존 96개 행동에 대한 마스크와 확률 계산을 적용한다. 학습은 수집 시 기록한 ID를 따라 기울기를 되돌려 보내고 손에 없는 카드의 출력 기울기는 0으로 둔다. 가중치는 카드별로 독립적이며 액터 입력 501개와 크리틱 입력 681개는 그대로다.

체크포인트 태그는 `LCPPO00I`다. 재개할 때도 `CARD_ID=1`을 지정하고 `CARD_HEAD`, `CARD_INPUT`, `BIDI`는 기본값으로 둔다. JAX 대전에서는 `load_native`가 파일 형식을 인식한다.

```bash
tmux new-session -d -s id1000 'CARD_ID=1 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
```

## 카드 특징을 연결한 MLP

`CARD_INPUT=1`은 액터의 501개 관측 뒤에 카드 헤드와 같은 손패 순서의 8×16개 특징을 붙인다. 첫 층은 629 → 512이며 128개 입력에 연결되는 65,536개 가중치를 0으로 초기화한 뒤 다른 가중치와 함께 학습한다. 나머지 층과 크리틱은 기본 MLP의 크기와 초기 난수열을 유지한다. 체크포인트 태그는 `LCPPO00X`다. 재개 시에도 `CARD_INPUT=1`을 지정한다. `CARD_HEAD`와 `BIDI`는 기본값으로 둔다.

```bash
tmux new-session -d -s concat1000 'CARD_INPUT=1 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
```

## 선택 사항인 Card Head

기본값은 기존 MLP(`CARD_HEAD=0`)다. `CARD_HEAD=1`은 [JAX의 context 모델](../src/lost_cities_jax/card_head.py)과 같은 순서로 손패 슬롯마다 16개 특징을 만든다. 공유 FP32 신경망(16 → 32 ReLU → 2)의 내기와 버리기 보정값을 각각 여섯 인출 행동의 로짓에 더한다. 원정 수에는 제한이 없다. Critic과 보상은 기본형과 같다.

```bash
tmux new-session -d -s cards 'CARD_HEAD=1 REPEAT=1 bash cuda/run.sh 100 0'
# 첫 명령이 끝나면 출력된 폴더의 실제 파일 경로를 사용한다.
tmux new-session -d -s cards-next 'CARD_HEAD=1 REPEAT=1 SAVE_EVERY=500 bash cuda/run.sh --resume runs/tmp/실행폴더/state.bin 2900'
tmux new-session -d -s cards-check 'bash cuda/check_card.sh runs/tmp/실행폴더/state.bin'
```

출력층과 편향은 0으로 초기화한다. 첫 층은 별도 난수열을 사용해 기본형의 초기 가중치와 미니배치 순서를 유지한다. 대국에서 계산한 특징을 저장해 PPO 갱신 시 같은 순서로 다시 가져온다. 역전파에서는 여섯 인출 행동의 기울기를 합하고, 카드별 기울기를 고정 순서로 합산해 기본 모델과 함께 클리핑하고 Adam으로 갱신한다.

`CARD_HEAD=3`은 손패 슬롯마다 독립된 16 → 32 ReLU → 2 신경망을 쓴다. 초기에는 공유형 가중치를 여덟 벌 복사하고 이후 슬롯별로 학습한다. 검증은 `CARD_HEAD=3 bash cuda/check_card.sh runs/tmp/실행폴더/state.bin`으로 실행한다.

`CARD_HEAD=4`는 같은 색 카드의 위치만 골라 공유 신경망(49 → 32 ReLU → 2)에 넣는다. 평가할 카드, 내 손패, 내 원정, 상대 원정의 순서로 12칸씩 표시하고 남은 덱 비율 한 칸을 붙인다. 투자 카드 3장도 서로 다른 칸을 쓴다. 합계, 최솟값, 개설 여부는 헤드에 제공하지 않는다. 기존 501차원 액터 입력과 크리틱은 유지한다.

```bash
tmux new-session -d -s raw-head 'CARD_HEAD=4 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
tmux new-session -d -s raw-check 'CARD_HEAD=4 bash cuda/check_card.sh runs/tmp/실행폴더/state.bin'
```

재개 시 같은 `CARD_HEAD` 값을 사용한다. 체크포인트 태그와 파라미터 수로 모델을 구별하며 구조가 다르면 재개를 거부한다. `check_card.sh`는 저장된 512개 게임으로 CUDA 특징과 로짓, 셔플된 미니배치 로짓, 해당 모델의 모든 카드 헤드 파라미터 기울기를 JAX와 대조한다. GPU 잠금이 풀린 뒤 실행된다.

### 카드 배치와 인출을 분리한 정책

`CARD_HEAD=5`는 공유 헤드가 손패 8장 × 내기·버리기 중 하나를 정하고 MLP가 그 선택에 따른 인출처를 정한다. 배치 a와 인출처 d의 결합 확률은 P(a) × P(d | a)다. MLP의 96개 출력을 배치별로 묶어 합법 인출처에만 log-softmax를 적용한 뒤 헤드 점수를 더한다. 따라서 인출 가능한 더미가 많아도 해당 배치의 확률이 커지지 않는다. 학습은 결합 분포에서 샘플링하고 기존 PPO 확률비와 엔트로피를 사용한다. 역전파에서 헤드는 배치별 기울기 합을 받고 MLP는 조건부 log-softmax를 거친 기울기를 받는다.

파라미터 수는 공유 보정형과 같고 체크포인트 태그는 `LCPPO00S`다. 재개할 때 `CARD_HEAD=5`와 `--resume`을 사용한다. JAX의 `policy_logits`는 결합 로짓을 반환한다. 96개 중 최댓값을 고르는 것과 배치, 인출 순으로 각각 최댓값을 고르는 것은 서로 다른 평가다.

```bash
tmux new-session -d -s split 'CARD_HEAD=5 REPEAT=1 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
tmux new-session -d -s split-check 'CARD_HEAD=5 bash cuda/check_card.sh runs/tmp/실행폴더/state.bin'
```

### 색상별 원정 헤드와 인출 헤드

`CARD_HEAD=6`은 기존 공유 Card Head에 원정 헤드를 더한다. 원정 헤드는 다섯 색에 같은 16 → 32 ReLU → 2 신경망을 적용한다. 같은 색 손패에는 등록과 버리기에 각각 같은 점수를 더한다. `CARD_HEAD=7`은 여기에 독립된 같은 크기의 인출 헤드를 더한다. 두 헤드는 같은 색상 입력을 사용한다. 기존 카드 특징에서 카드 숫자·투자 여부를 해당 색 버림패 맨 위 카드 기준으로 바꾸고(빈 더미는 둘 다 0), 손패 최저 카드 여부를 상대 원정 길이/8로 바꾼다.

인출 헤드는 카드를 낸 직후에 해당 더미 맨 위 카드를 원정에 등록할 수 있는 경우와 없는 경우의 보정값을 각각 낸다. 예를 들어 같은 색 7을 가져올 때 5를 등록한 경우와 9를 등록한 경우에 서로 다른 출력을 사용한다. 덱에는 보정을 주지 않는다. 모든 보정값을 더한 뒤 기존 마스크로 96개 행동의 결합 분포를 만든다. 보상, 크리틱, 합법수는 그대로다.

`LCPPO002`에서 본체 뒤에 각각 1,220개와 1,830개의 파라미터를 저장한다. 재개와 `cuda/check_card.sh` 검증에는 학습 때 쓴 `CARD_HEAD`를 지정한다.

```bash
tmux new-session -d -s expedition 'TRAIN_GPU=3060 CARD_HEAD=6 GAE_LAMBDAS=0.60 REPEAT=1 SAVE_EVERY=250 bash cuda/run.sh 500 0'
tmux new-session -d -s both 'TRAIN_GPU=3090 CARD_HEAD=7 GAE_LAMBDAS=0.60 REPEAT=1 SAVE_EVERY=250 bash cuda/run.sh 500 0'
```

### 손패 셀프 어텐션

`CARD_HEAD=2`는 16개 특징에서 만든 32차원 ReLU 출력을 손패 8장의 토큰으로 사용한다. [CUDA 구현](attention.cuh)은 16차원씩 두 헤드로 전체 손패에 셀프 어텐션을 적용한다. 헤드별로 Q와 K의 내적을 4로 나누고 softmax를 적용한 뒤 V의 가중합을 구한다. 두 헤드의 출력을 이어 붙여 32차원으로 투영하고 기존 ReLU 출력에 더한다. 그 뒤 기존 내기·버리기 층을 적용한다. 위치 인코딩과 추가 정규화 층은 없다.

```bash
tmux new-session -d -s attention 'CARD_HEAD=2 REPEAT=1 SAVE_EVERY=100 bash cuda/run.sh 500 0'
# 학습이 끝나면 실제 체크포인트 경로로 실행한다.
tmux new-session -d -s attention-check 'CARD_HEAD=2 bash cuda/check_card.sh runs/tmp/실행폴더/state.bin'
```

어텐션은 FP32로 계산하며 가중치 4,096개를 더한다. 각 배열의 기존 카드형 파라미터 610개 뒤에 Q·K·V를 한 행으로 묶은 [32, 96] 행렬과 출력 [32, 32] 행렬을 저장한다. 검증 스크립트는 카드형과 어텐션의 기울기 4,706개를 모두 검사한다.

## 한 GPU에서 모델 여러 개 학습하기

`MODELS`는 한 프로세스에서 함께 학습할 모델 수다. 1~8까지 지정할 수 있으며 기본값은 1이다. 모델 수별로 별도 빌드가 캐시된다. 하나의 CUDA Graph에서 같은 연산을 모델별로 묶는다. 게임 진행, GAE, 손실, 역전파 보조 연산과 Adam 커널은 그리드 z축을 모델 번호로 사용한다. 행렬곱은 단독 실행과 같은 형상 및 호출을 유지한다. 각 모델이 512개 환경, 자체 가중치와 Adam 모멘트, 독립적인 대국 및 셔플 난수 상태를 사용한다. 업데이트 횟수와 Adam 스텝은 함께 진행한다.

```bash
# 시드 10~13으로 각각 PPO250 학습
tmux new-session -d -s ppo-seeds 'MODELS=4 SAVE_EVERY=50 bash cuda/run.sh 250 10'

# 동일한 초기 시드에서 서로 다른 학습률로 PPO100 학습
tmux new-session -d -s ppo-rates 'MODELS=2 SAME_SEED=1 LEARNING_RATES=0.0003,0.0001 bash cuda/run.sh 100 17'
```

예시는 각각 GPU가 비어 있을 때 실행한다. `LEARNING_RATES`를 지정할 때는 모델당 양수 한 개를 쉼표로 구분한다. 생략하면 모두 0.0003이다. 출력 디렉터리의 `config.log`에 시드와 학습률을 남긴다. `run.log`의 model은 0부터 시작한다. 각 업데이트의 seconds와 actions_per_second는 배치 전체의 경과 시간과 합산 처리량이므로 여러 행을 합하지 않는다.

`ENTROPY_COEFS`는 각 모델의 PPO 엔트로피 보너스 계수다. 기본값은 0.01이며 모델당 0 이상의 유한한 수를 하나씩 지정한다. 모델 번호순으로 입력하고 `config.log`의 `entropy_coef`에서 확인한다. 체크포인트에는 계수가 저장되지 않으므로 학습을 재개할 때 같은 계수를 다시 지정한다.

```bash
tmux new-session -d -s entropy 'MODELS=3 SAME_SEED=1 ENTROPY_COEFS=0,0.05,0.2 SAVE_EVERY=250 bash cuda/run.sh 1000 0'
```

`GAE_LAMBDAS`는 모델별 GAE λ를 0 이상 1 이하로 지정한다. 생략하면 각 모델에 0.97을 사용한다. λ=0은 한 턴의 TD 오차만 사용하고, λ=1은 경기 종료 또는 수집 구간 끝까지 TD 오차를 누적한다. 구간 끝에서 경기가 진행 중이면 마지막 가치 추정치를 쓴다. 적용값은 `config.log`의 `gae_lambda`에서 확인한다. λ는 체크포인트에 저장되지 않으므로 재개할 때 다시 지정한다.

```bash
tmux new-session -d -s gae 'MODELS=3 SAME_SEED=1 GAE_LAMBDAS=0.90,0.97,1.00 SAVE_EVERY=250 REPEAT=1 bash cuda/run.sh 1000 0'
```

모델이 여러 개면 `state.bin.0`, `state.bin.1`처럼 각각 v2로 저장한다. 중간 저장은 `state.bin.update50.0`과 같은 형식이다. 파일 하나를 선택해 기본 단일 모델 모드로 재개할 수 있다. **학습률은 체크포인트에 저장되지 않으므로 재개할 때 기존 값을 직접 지정한다.** TRACE와 재개 및 warm-start는 단일 모델로 실행한다. REPEAT는 모든 모델의 최종 파일을 비교한다.

```bash
tmux new-session -d -s check-batch 'bash cuda/test_batch.sh'
# 별도로 시드 0~7을 각 20회씩, 모델 수 1·2·4·8별로 반복해 체크포인트 비교
tmux new-session -d -s bench-batch 'bash cuda/bench_batch.sh 20 > runs/tmp/batch.log 2>&1'
# 완료 후
uv run python cuda/report_batch.py "$(head -1 runs/tmp/batch.log)"
```

벤치마크는 같은 컨테이너에서 훈련 프로세스 실행부터 종료까지의 시간을 합산한다. 빌드와 Docker 시작은 제외한다. 반복 처리량은 각 실행의 첫 두 업데이트를 제외한다. 메모리는 두 번째 업데이트 시점에 GPU 전체 사용량을 읽은 값이다.

## 중간 저장과 이어서 학습

학습을 마치면 마지막 업데이트의 `state.bin`을 저장한다. `SAVE_EVERY=500`을 지정하면 완료한 누적 업데이트가 500의 배수일 때 `state.bin.update500` 같은 중간 파일도 남긴다. 마지막 업데이트는 `state.bin` 한 번만 저장한다. 각 파일은 임시 파일 작성이 끝나면 이름을 바꿔 공개한다.

```bash
tmux new-session -d -s native-ppo 'SAVE_EVERY=500 bash cuda/run.sh 1000 0'
```

`--resume` 뒤에는 체크포인트 경로와 **추가로 학습할 횟수**를 넣는다. 아래 명령은 1,000회 학습한 파일에서 2,000회 더 학습해 누적 3,000회에 도달한다. 원본은 읽기 전용으로 마운트하며 결과는 새 폴더에 쓴다. 시드와 난수 상태는 저장된 값을 사용한다.

```bash
tmux new-session -d -s continue-ppo 'SAVE_EVERY=500 bash cuda/run.sh --resume runs/tmp/cuda-dD9GNZ/state.bin 2000'
```

구형 파일에는 대국과 난수 상태가 없다. `--resume`은 이 파일을 거부한다. 구형 가중치와 Adam 상태에서 새 대국으로 계속하려면 `bash cuda/run.sh --warm-start 경로 추가횟수 시드`를 tmux에서 실행한다. 이전 대국과 이어지지 않으므로 연속 학습과 결과가 달라질 수 있다.

저장 시점은 업데이트가 끝난 직후다. 프로세스가 도중에 종료되면 마지막으로 저장이 완료된 업데이트에서 복구할 수 있다. GPU와 Docker 이미지, 코드 및 학습 설정이 달라지면 비트 단위 일치를 보장하지 않는다.

## 검증

`tmux new-session -d -s native-resume 'bash cuda/test_resume.sh'`는 연속 5회와 2회 저장 후 3회 재개를 비교하고 잘린 파일을 거부하는지 확인한다.

JAX가 설치된 CPU 컨테이너에서 다음 명령으로 한 경기의 고정 입력을 생성한다. 저장소와 runs/tmp를 공유해야 한다.

```bash
mkdir -p runs/tmp
JAX_PLATFORMS=cpu uv run python cuda/oracle.py runs/tmp/match.bin
```

호스트에서 세 번째 인자로 저장소 기준 경로를 지정하면 학습 전에 재생 검사를 실행한다. REPEAT=1은 같은 바이너리로 두 번 학습하고 최종 상태 파일을 비교한다.

```bash
tmux new-session -d -s native-check 'REPEAT=1 bash cuda/run.sh 100 0 runs/tmp/match.bin'
```

검사는 JAX의 덱과 선공 결정, 행동 열을 CUDA에서 재생한다. 매 턴 합법 행동 마스크, 양쪽 Critic 입력(앞 501개가 Actor 입력), 최종 점수 차를 비교한다. 관측값의 절대 허용 오차는 1e-6이다.

### 순차 실행의 최초 차이 추적

```bash
tmux new-session -d -s native-trace 'TRACE=1 REPEAT=1 SAVE_EVERY=25 bash cuda/run.sh 250 0 > runs/tmp/trace.log 2>&1'
# 자동 비교 결과를 다시 확인하려면
out=$(head -1 runs/tmp/trace.log)
uv run python cuda/compare_trace.py "$out/state.bin.trace.tsv" "$out/repeat.bin.trace.tsv"
```

`TRACE=1`은 별도 바이너리를 빌드한다. `REPEAT=1`을 함께 지정하면 종료 시 호스트에서 uv로 두 기록을 비교해 처음 다른 행을 출력한다. 각 행에는 업데이트, 에폭, 위치, 출력 이름, 64비트 해시가 기록된다. 에폭 0은 자가대국으로 위치가 턴 번호다. 256은 마지막 가치 추정과 GAE 구간이다. 에폭 1~4에서는 위치가 미니배치 번호다. 턴과 미니배치는 0부터 세며 -1은 에폭 준비 단계다. cuBLAS 계열은 API 호출의 출력만 관찰한다.

F의 디코더 역전파를 조사할 때는 위 명령에 `DEEP_SETS=6 GAE_LAMBDAS=.60`을 추가하고 학습 인자를 `200 1`로 바꾼다. `sets.dw`는 각 층의 가중치 기울기, `sets.da`는 이전 층으로 전파할 기울기, `sets.dx`는 디코더 입력 기울기다. `sets.ds`는 색별 인코더로 모은 기울기, `sets.g`는 전체 액터 기울기다. 첫 차이 이후 다시 같아질 수도 있으므로 `adam.w`, `sets.logits`, `act.games`까지 대조한다.

F의 FP32 기준 구현에서 `SETS_CHECK_DX=1`을 켜면 각 학습 미니배치에서 디코더 입력 기울기 행렬곱을 같은 피연산자로 두 번 실행한다. 두 결과의 비트가 다른 원소는 실행당 처음 32개까지 `sets.dx mismatch`로 남기고 학습 종료 후 스크립트가 오류를 반환한다. `a`는 실제 학습에 사용되는 결과이고 `b`는 별도 버퍼의 두 번째 결과다. `fma`는 오류 위치의 내적을 단순한 순서로 다시 계산한 참고값이다. 누적 순서가 다를 수 있으므로 정답으로 간주하지 않는다. 약 91 MiB가 추가되며 기본 학습 경로에서는 꺼져 있다.

```bash
tmux new-session -d -s check-dx 'TRAIN_GPU=3090 DEEP_SETS=6 SETS_KERNEL=reference SETS_CHECK_DX=1 GAE_LAMBDAS=.60 REPEAT=1 bash cuda/run.sh 250 2 > runs/tmp/check-dx.log 2>&1'
```

중간값의 해시는 충돌 가능성이 있다. 최종 파일은 `REPEAT=1`에서 별도로 바이트 단위로 비교한다. 추적 커널과 동기화가 실행 타이밍을 바꾸므로 속도 측정 시에는 추적을 끈다.

## 구현 범위

- `game.cuh`는 카드 위치와 더미, 원정 점수, 공개 정보, 3라운드 누적 점수와 선공을 관리한다. 관측은 게임마다 128개 스레드가 양쪽 카드 정보를 병렬로 읽고 공유 메모리에서 정수 점수를 합산한다.
- `ppo.cuh`는 512게임 × 256턴 자가대국과 두 좌석의 GAE를 계산한다. 매 턴 한 좌석만 Actor를 학습한다. 점수 차 변화량을 50으로 나누며 감마 1, 람다 0.97, PPO 클립 0.2, 엔트로피 계수 0.01, 가치 손실 계수 0.5를 사용한다.
- `net.cuh`와 `fused.cuh`는 별도 512×3 ReLU MLP 두 개와 cuBLASLt BF16 행렬곱, FP32 누산, 전역 기울기 노름 제한 0.5와 FP32 Adam을 구현한다. 파라미터 원본은 FP32다. 은닉층은 BF16 편향 사본과 ReLU를 행렬곱에 결합한다. 출력층 편향과 손실은 FP32다. 학습률은 0.0003이다.
- 첫 층의 BF16 입력과 가중치 사본은 Actor 501차원을 512로, Critic 681차원을 688로 0을 채워 정렬한다. 체크포인트는 원래 크기를 유지한다. 은닉층으로 역전파하는 행렬곱은 FP32 누산 후 BF16으로 저장하고, 파라미터 기울기는 FP32로 저장한다. Critic 출력은 스칼라이므로 마지막 층의 역전파와 ReLU 미분을 한 커널에서 처리한다.
- 자가대국과 GAE는 첫 업데이트에서 CUDA Graph로 기록한다. 행동 선택에 필요 없는 Critic은 대국 수집 후 저장된 양쪽 관측을 8턴씩 묶어 계산한다. 마지막 상태의 가치는 별도로 계산해 GAE에 사용한다.
- PPO는 한 에폭의 32개 미니배치 연산을 별도 CUDA Graph로 기록해 재사용한다. 매 에폭 직전에 셔플 순서와 각 Adam 스텝의 편향 보정 계수를 새로 계산한다.
- 최소 관측 MLP는 미니배치 안에서 액터와 크리틱의 순전파를 서로 다른 스트림에 넣고 손실을 계산하기 전에 합친다. 역전파도 병렬 실행한 뒤 합쳐서 공통 기울기 노름을 계산한다. 각 스트림은 독립 cuBLAS 핸들과 작업 공간을 사용한다. 중간값 추적 모드에서는 순차 실행한다.
- 각 턴에 시드와 인덱스로 고유한 64비트 키를 부여하고 CUB 기수 정렬로 섞는다. 행동 샘플링과 정책 손실 계산은 32개 스레드가 96개 행동을 나눠 처리한다.
- `main.cu`는 신경망 초기화, 커널 호출, 에폭별 셔플 시드 생성, 로깅과 저장을 맡는다. 업데이트당 4에폭 × 32미니배치다. 설정은 소스에 고정돼 있다.
- 초기화 분포, 난수 생성기, 중간 반올림이 JAX와 다르다. 두 구현의 학습 궤적이 같다고 가정하지 않는다. 게임과 정책 샘플링은 게임별 xorshift32 상태를 공유한다.

`checkpoint.cuh`의 v2 파일은 40바이트 헤더(`LCPPO002`, 학습 구조와 시드 등), 모델 데이터, 게임별 난수 상태가 포함된 `Game` 512개, 셔플용 MT19937 상태 순서다. 모델 데이터는 int32 Adam 스텝과 FP32 파라미터, 1차 모멘트, 2차 모멘트 각 1,706,593개다. 각 배열은 Actor, Critic, 선택적 Card Head 순서이며 카드형은 610개, 어텐션 카드형은 4,706개, 슬롯 독립형은 4,880개, 위치 입력 공유형은 1,666개가 추가된다. 층마다 [입력, 출력] 행 우선 가중치와 편향을 저장한다. `scripts/past/eval_cuda.py`는 이 모델을 모두 읽는다. Orbax 형식과는 호환되지 않는다.

### 계층적 Deep Sets 액터

`DEEP_SETS=1`은 501차원 공개 관측을 받는 액터를 [색상 공유 모델](sets.cuh)로 교체한다. 독립 681차원 MLP 크리틱과 기존 PPO를 사용한다. 체크포인트 태그는 `LCPPO00E`이고 아래는 A 모델의 예시다.

- 같은 색 12장의 (숫자 또는 투자, 관측 위치) 임베딩을 합한다. CUDA에서는 조합별 개수에 가중치 행렬을 곱해 같은 합을 구한다. 투자 카드 세 장은 같은 등급이다.
- 색별 기존 관측 12개와 편향을 더한 뒤 ReLU를 적용해 64차원 표현을 얻는다. 다섯 색의 평균이 전역 표현이다.
- 손패 8장과 덱 및 버림 더미 5개에 동일한 디코더를 적용한다. 입력은 해당 색 표현과 전역 표현, 카드 등급 원핫, 색과 무관한 경기 정보 21개, 편향이다. 덱은 해당 색과 카드 등급을 0으로 둔다.
- 손패의 등록·버리기 점수와 출처별 인출 점수를 더한 뒤 기존 합법수 마스크를 쓴다. 같은 두 인출처가 합법이면 둘의 상대 점수는 배치에 따라 바뀌지 않는다. 색상 번호와 정렬 순번은 점수 계산에 넣지 않는다.

```bash
tmux new-session -d -s sets 'TRAIN_GPU=3090 DEEP_SETS=1 GAE_LAMBDAS=0.60 SAVE_EVERY=250 REPEAT=1 bash cuda/run.sh 500 0'
# 학습이 끝난 후 실행 폴더를 root에 지정한다.
TRAIN_GPU=3060 bash cuda/check_sets.sh "$root/state.bin"
ln -s state.bin "$root/sets.bin"
ln -s state.bin.update250 "$root/sets250.bin"
TRAIN_GPU=3060 RECORD_MOVES=sets bash scripts/pure_arena.sh "$root" v4
TRAIN_GPU=3090 RECORD_MOVES=sets bash scripts/pure_arena.sh "$root" v5
TRAIN_GPU=3060 RECORD_MOVES=sets bash scripts/pure_arena.sh "$root" self
```

검증은 체크포인트에 저장된 512개 게임에서 CUDA 로짓과 임의의 상류 기울기에 대한 전체 액터 미분을 [JAX 참조 구현](../src/lost_cities_jax/deep_sets.py)과 비교한다. 평가에는 기존 JAX Docker 환경을 사용하며 `root`는 저장소 기준 `runs/tmp/` 하위 상대 경로다.

#### 크기와 배치·인출 상호작용 비교

`DEEP_SETS` 값으로 구조를 선택한다. 같은 태그 안에서 액터 가중치 수가 달라 로더가 구조를 판별한다. 재개와 CUDA 검증에는 해당 모델을 학습할 때 쓴 값을 지정한다.

| 모델 | 값 | 색상 표현 | 집계 후 전역층 | 행동 은닉층 | 상호작용 | 액터 저장값 수 |
|---|---:|---|---|---|---|---:|
| A | 1 | 64 | 없음 | 64 | 없음 | 16,064 |
| B | 2 | 256 × 2 | 256 × 2 | 512 × 2 | 없음 | 761,344 |
| C | 3 | 64 | 없음 | 64 | 있음 | 19,136 |
| D | 4 | 256 × 2 | 256 × 2 | 512 × 2 | 있음 | 785,920 |
| E | 5 | 64 | 연결 320 | 64 | 없음 | 32,448 |
| F | 6 | 64 | 연결 320 | 64 | 있음 | 35,520 |
| G | 7 | 64 | 나머지 평균·최댓값 128 | 64 | 있음 | 23,232 |
| F 보조 학습 | 8 | 64 | 연결 320 | 64 | 있음 | 36,672 |
| F 원정 장수 | 9 | 64 | 연결 320 | 64 | 있음 | 36,544 |

`DEEP_SETS=9 SETS_KERNEL=reference`는 F의 디코더에 행동 직전 자기 원정 장수(0~12)의 원핫 13개와 정렬용 0 세 개를 추가한다. 손패 8개와 색상별 더미 5개는 해당 색을 사용하고 덱은 전부 0이다. 디코더의 새 16×64개 가중치는 0에서 시작한다. 보조 손실은 없다.

`DEEP_SETS=8 SETS_KERNEL=reference`는 F와 같은 정책을 초기화하고 공유 색 표현 뒤에 학습 전용 선형 출력 18개를 추가한다. 원정 장수 13범주, 투자 수 4범주의 교차 엔트로피와 현재 원정 점수를 40으로 나눈 값의 제곱 오차 절반을 더해 표본과 다섯 색에 걸쳐 평균하고 0.1을 곱한다. 예측은 자기 공개 원정만 대상으로 하며 보상과 크리틱 입력은 유지한다. 학습 로그의 last_loss는 기존 PPO 항만 표시한다. 체크포인트는 보조 파라미터와 Adam 상태까지 포함하며 대국에서는 추가 출력을 계산하지 않는다.

`SETS_BONUS_WEIGHT`는 8장 이상인 자기 원정의 세 보조 항에 곱할 정수다. 기본값은 1이며 1~999를 허용한다. 분모는 전체 원정 수로 유지한다. 예를 들어 `DEEP_SETS=8 SETS_BONUS_WEIGHT=32`로 실행하면 해당 행의 보조 기울기가 32배가 된다. PPO 보상은 유지한다. 값은 config.log에 기록하며 체크포인트에는 저장하지 않으므로 재개와 cuda/check_sets.sh 실행에도 같은 값을 지정한다.

C, D, F, G는 등록·버리기·인출마다 8차원 벡터 두 개를 추가로 출력한다. 배치와 인출의 첫 벡터 내적은 항상, 두 번째 내적은 두 카드가 같은 색일 때만 더한다. 두 항 모두 √8로 나눈다. 덱에는 색이 없다. 배치 쪽 벡터의 가중치만 0으로 초기화해 시작 시 추가 점수가 0이고 첫 업데이트에서 기울기를 받는다. 같은 크기의 모델끼리는 기존 부분의 초기 가중치가 같다. 각 액터에는 입력을 정렬하기 위한 0 다섯 개에 연결된 5 × 색상 너비만큼의 가중치가 포함돼 있다.

```bash
# D 예시. 다른 구조도 학습과 검증에 같은 번호를 지정한다.
tmux new-session -d -s sets-d 'TRAIN_GPU=3090 DEEP_SETS=4 GAE_LAMBDAS=0.60 SAVE_EVERY=250 REPEAT=1 bash cuda/run.sh 500 0'
DEEP_SETS=4 bash cuda/check_sets.sh "$root/state.bin"
# 모델별로 위의 sets.bin, sets250.bin 링크를 만들고 V4, V5 및 self를 실행한다.
# a~d는 각 모델의 링크와 arena 디렉터리가 있는 경로다. 집계는 저장소 루트에서 한다.
JAX_PLATFORMS=cpu uv run python -m scripts.past.sets_comparison "$out" "$a" "$b" "$c" "$d"
JAX_PLATFORMS=cpu uv run python -m scripts.past.sets_draw_probe "$a/arena/v5-sets.npz" "$out/probe.csv" "$a/sets.bin" "$b/sets.bin" "$c/sets.bin" "$d/sets.bin"
```

[짝지은 비교](../scripts/past/sets_comparison.py)는 동일한 배치 시드와 선택 키로 생성한 결과를 입력으로 받는다. V5는 저장된 덱, 좌석, 시작 동전까지 일치하는지 확인한다. [인출 진단](../scripts/past/sets_draw_probe.py)은 고정된 기보에서 같은 색의 합법적인 숫자 카드 두 장 사이에 버림패 맨 위 숫자가 있는 경우만 본다. 각각을 등록한다고 가정해 해당 더미와 덱만 남겼을 때의 조건부 더미 인출 확률을 비교한다.

#### 색상 공유 MLP와 연결

E와 F는 A와 C의 색별 64차원 출력을 고정된 순서로 이어 붙인다. 디코더 입력은 해당 색 64개, 전체 색 320개, 등급 10개, 경기 정보와 상수 22개다. 색별 인코더와 후보별 디코더는 공유한다. 전역 입력의 위치마다 별개 가중치를 두므로 색을 바꿨을 때 같은 판단이 보장되지 않는다.

초기 전역 가중치는 평균 모델의 해당 행을 5로 나누어 다섯 벌 복사한다. 다른 초기 파라미터와 난수 흐름은 유지한다. 실수 산술에서 초기 로짓은 같고 학습 후 각 슬라이스가 독립적으로 갱신된다. 재현할 때 학습과 검증에 각각 `DEEP_SETS=5` 또는 `6`을 지정하고 위와 같이 평가한다.

```bash
JAX_PLATFORMS=cpu uv run python -m scripts.past.sets_comparison --concat "$out" "$a" "$c" "$e" "$f"
for probe in color draw; do
  JAX_PLATFORMS=cpu uv run python -m "scripts.sets_${probe}_probe" "$a/arena/v5-sets.npz" "$out/$probe.csv" "$a/sets.bin" "$c/sets.bin" "$e/sets.bin" "$f/sets.bin"
done
```

[색 변경 진단](../scripts/past/sets_color_probe.py)은 각 경기에서 한 수를 골라 색 순서를 네 번 순환시킨다. 손패의 새 정렬 순서와 더미 번호를 원래 행동에 맞춰 비교한다. [E·F 결과](../docs/results/scratchpad/2026-12-30-shared-concat/README.md)

#### 대상 색을 제외한 평균과 최댓값

G(`DEEP_SETS=7`)는 손패 카드와 버림 더미마다 해당 색 표현 64개에 나머지 네 색의 좌표별 평균과 최댓값을 각각 64개씩 붙인다. 덱은 해당 색을 0으로 두고 다섯 색을 모두 집계한다. 기존 등급과 경기 정보 등을 포함해 후보당 입력은 224개다. 최댓값이 같으면 기울기를 같은 비율로 나눈다. C의 초기 가중치와 난수 순서를 유지하고 새 최댓값 가중치는 0에서 시작한다. 이미 평균의 대상 색 집합이 달라서 C와 초기 정책까지 같지는 않다.

```bash
tmux new-session -d -s sets-g 'TRAIN_GPU=3060 DEEP_SETS=7 SETS_KERNEL=reference GAE_LAMBDAS=0.60 SAVE_EVERY=250 REPEAT=1 bash cuda/run.sh 500 0'
# 각 폴더에 sets.bin과 sets250.bin을 연결하고 위와 같이 self, v4, v5를 평가한다.
TRAIN_GPU=3060 DEEP_SETS=7 bash cuda/check_sets.sh "$g/state.bin"
JAX_PLATFORMS=cpu uv run python -m scripts.past.sets_comparison --remaining "$out" "$c" "$f" "$g"
JAX_PLATFORMS=cpu uv run python -m scripts.past.sets_color_probe --remaining "$a/arena/v5-sets.npz" "$out/color.csv" "$c/sets.bin" "$f/sets.bin" "$g/sets.bin"
JAX_PLATFORMS=cpu uv run python -m scripts.past.sets_draw_probe "$a/arena/v5-sets.npz" "$out/draw.csv" "$c/sets.bin" "$f/sets.bin" "$g/sets.bin"
```

[실측과 F 재개 기록](../docs/results/scratchpad/2026-12-30-sets-remaining/README.md)

#### Deep Sets 커널 선택과 프로파일링

기존 학습을 재현할 때는 기본값 `SETS_KERNEL=reference`를 쓴다. 학습, 재개, `check_sets.sh`에 같은 구조와 커널을 지정한다. 네 경로가 가중치 배치와 체크포인트 형식을 공유한다. 커널 선택은 실행 폴더의 `config.log`에 숫자로 기록하며 체크포인트에서 자동 복원하지 않는다.

| SETS_KERNEL | 번호 | 지원 모델 | 액터 계산 |
|---|---:|---|---|
| reference | 0 | A–G | FP32, 후보별 입력 구성 |
| split | 1 | B, D | FP32, 색별·전역 투영 재사용 |
| bf16 | 2 | A–G | BF16 행렬곱, 은닉층 ReLU 융합 |
| fast | 3 | B, D | split과 bf16을 함께 적용 |

[분해 구현](sets_split.cuh)은 첫 디코더의 가중치를 입력 열에 따라 나눈다. 색 부분은 5번, 공통 부분은 한 번만 투영한다. 후보 14개는 필요한 색과 공통 투영에 등급별 가중치 행을 더한 후 ReLU를 적용한다. 역전파에서 한 등급의 기울기는 그 등급이 등장한 후보들의 합이다. 128개씩 부분합을 구한 뒤 고정 순서로 더한다.

혼합 정밀도에서는 BF16 가중치 사본과 활성값을 사용한다. 행렬곱 누산, 행동 로짓, 파라미터 기울기 저장, 원본 가중치와 Adam 상태는 FP32다. 점수 출력은 3개 또는 51개를 각각 8개와 56개로 임시 정렬한다. 덧셈 순서나 정밀도가 달라지면 이후 자가대국이 달라질 수 있다. 평가는 저장된 FP32 가중치로 JAX에서 한다.

```bash
tmux new-session -d -s sets-fast 'TRAIN_GPU=3090 DEEP_SETS=4 SETS_KERNEL=fast GAE_LAMBDAS=0.60 SAVE_EVERY=250 REPEAT=1 bash cuda/run.sh 500 0'
# root에 학습 폴더를 지정한 뒤 GPU가 비었을 때 실행한다.
tmux new-session -d -s sets-profile "TRAIN_GPU=3090 DEEP_SETS=4 GAE_LAMBDAS=0.60 bash cuda/bench_sets.sh '$root/state.bin' 12"
```

[측정 스크립트](bench_sets.sh)는 같은 시작 파일에서 지원하는 경로마다 12회씩 두 번 재개하고 최종 상태의 바이트 일치를 확인한다. 기본 시드는 0이다. `runs/tmp/sets-profile-*` 아래에 체크포인트 해시, 모드별 로그, [집계 스크립트](profile_sets.py)의 결과를 남긴다.

- `profile.csv`의 중앙값은 각 실행의 첫 4회를 뺀 업데이트 시간이다. 단계별 시간은 첫 실행 3회차 CUPTI 기록의 커널 합이다. 구간 표시용 커널은 합산에서 제외한다. rollout과 training은 시간 순서로, encoder와 decoder, readout, other는 기능별로 같은 기록을 나눈 것이므로 두 분류를 합산하지 않는다.
- `kernels.csv`는 단계별 CUDA 커널 이름과 누적 ms를 담는다.
- `diagnostics.csv`는 원본 게임 512개에서 JAX와 비교한 로짓과 기울기 오차, 합법수 분포의 총변동거리(TV), 최빈 행동이 달라진 수를 담는다. 대형 FP32 기준 경로에서 원소별 기울기 검증이 실패하면 각 층 활성과 영점 근처의 ReLU 부호 차이를 검사하고 같은 미분 분기로 다시 비교한다. 혼합 정밀도 검사 기준은 큰 오류를 걸러내기 위한 값이다. 승률 보존은 별도 대전으로 확인해야 한다.

[2026-12-30 실측](../docs/results/scratchpad/2026-12-30-sets-ablation/README.md)
