# 6개 구조 × 5시드 PPO1000

2026년 12월 31일 전력 제한 변경 후 비교다. 학습 시드는 1~5다. 3090 280W에 1·3·5, 3060 Ti 200W에 2·4를 배정한다. 같은 시드의 여섯 구조를 같은 GPU에서 모두 훈련한다. 이전 350W 파일을 사용하지 않는다.

| 기록 이름 | 구조 | 설정 |
|---|---|---|
| pure | 최소 관측 Pure MLP D | PURE_MLP=1 |
| standard | 표준 MLP | 기본 |
| card | 표준 MLP + 공유 Card Head | CARD_HEAD=1 |
| mean | Deep Sets C | DEEP_SETS=3 |
| concat | Shared Concat F | DEEP_SETS=6 |
| others | Mean-Max G | DEEP_SETS=7 |

- λ 0.60, γ 1.0, 학습률 0.0003, 엔트로피 계수 0.01, 512환경 × 256수, 미니배치 4,096개 샘플, 4에폭을 고정한다. C·F·G는 reference 커널이다. Pure는 액터와 크리틱이 모두 최소 관측, 나머지는 표준 크리틱을 쓴다. Pure와 표준의 차이에 관측과 크리틱 정보가 함께 들어간다.
- 조건마다 독립 실행 두 번의 전체 체크포인트를 PPO250·500·750·1000에서 비교한다. F는 SETS_CHECK_DX=1로 중간 행렬곱도 검사한다. 해당 중복 연산 시간이 F 시간에 포함된다. 각 실행에서 첫 번째 파일을 평가하며 불일치를 숨기거나 유리한 쪽을 고르지 않는다.
- PPO250·500·1000에서 V4전과 V5전, 같은 시드의 모델 간 15개 조합을 평가한다. 512개 배분에서 좌석 교환, 확률 선택으로 1,024경기씩 진행한다. 동일한 lc-strategy-v1 test 국면도 평가한다. 750은 재현성 점검용이다.
- 주 비교는 PPO1000 상대별 3라운드 점수 차, 승률과 개설 수다. 각 모델의 다른 다섯 구조 상대 평균도 별도 집계한다. 시드별 결과를 먼저 구한 뒤 평균과 시드 단위 Student t 95% 구간을 보고한다. 동일 시드, 다른 구조의 차이는 대응 비교한다. 다중 비교는 보정하지 않는다. 상대별 결과와 기초 문제 정답률로 인간 수준을 단정하지 않는다.

## 실행 방법

[GPU 설정과 잠금](../run.md)을 확인한 뒤 새 디렉터리에 실행한다. 각 평가 작업은 체크포인트가 준비될 때까지 기다린다. 두 GPU를 나눠서 각각 훈련 작업과 대전 작업을 하나씩 띄운다. 평가 스위트는 CPU에서 실행한다.

```bash
root=runs/tmp/six
mkdir -p "$root"
for gpu in 3090 3060; do
  tmux new-session -d -s six$gpu "bash scripts/past/six_train.sh $root $gpu >$root/train$gpu.log 2>&1"
  tmux new-session -d -s sixeval$gpu "bash scripts/past/six_eval.sh $root $gpu >$root/eval$gpu.log 2>&1"
done
tmux new-session -d -s sixevalcpu "bash scripts/past/six_eval.sh $root cpu >$root/cpu.log 2>&1"
```

공통 테스트 뱅크는 `BENCH_BANK`로 지정하며 기본 위치는 `runs/tmp/lc-v1/test`다. [테스트 국면 생성 방법](../strategy-bench.md)을 따른다. 실제 실험은 `runs/tmp/six-20261231` 아래 소스 사본과 호스트의 동일 GPU 잠금 파일을 공유했다.

## 실행 중 변경

10시 56분에 사용자가 3060 Ti를 비우도록 요청했다. 그 시점의 시드 2 F와 Pure 완료본과 표준 MLP 중단본을 주 비교에서 제외하고 별도 보관했다. 시드 2와 4를 3090으로 재배정해 최종 비교의 모든 학습과 대전을 3090에서 진행한다. 학습 순서는 1, 3, 5, 2, 4다. 재현할 때는 위 GPU 반복문을 한 번만 실행하며 `gpu=3090-only`를 사용한다. 이때 CPU 작업은 동일하다.

```bash
uv run python -m scripts.past.six_report "$root" runs/tmp/six-report
```
