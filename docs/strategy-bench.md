# Lost Cities 전략 벤치마크 v1

[통합 평가 가이드](evaluation.md)에서 대전 성적과 전략 문제 결과를 함께 해석하는 방법을 확인할 수 있다.

모델이 기본 플레이를 언제 바꾸는지 고정된 국면에서 검사한다. [첫 비교 결과](results/scratchpad/2026-12-30-strategy-bench-v1/README.md)와 [모델별 비교표](results/scratchpad/2026-12-30-strategy-bench-v1/comparison.md)를 함께 본다.

## 채점 규약

1. **자연 국면**에서는 V4끼리 둔 3라운드 경기의 모든 수를 사용한다. 최종 라운드의 마지막 덱 한 장에서 덱을 뽑아 종료하는 수끼리 비교한다. 최선과 같은 점수를 내는 수는 모두 정답이다. 종료 확률, 종료한 경우의 실수율, 종료한 경우의 평균 점수 손실을 함께 읽는다. 버림 더미에서 뽑아 더 진행하는 선택은 보류다. 확률 지표는 국면별 종료 확률을 합한 값으로 나누므로 종료 확률이 높은 국면의 비중이 크다. 종료 확률이 0이면 조건부 지표가 비어 있다.
2. **종반 문제**에서는 실제 규칙에 따라 세 라운드를 재생해 도달한 국면을 사용한다. 자유 선택과 덱 인출 강제 조건을 따로 묻는다. 자유 선택으로 종료 확률을 재고, 강제 조건에서 놓친 점수와 정답 수를 계산한다. 학습한 정책이 덱 인출 외의 수만 고르더라도 강제 조건에 답해야 한다.
3. **행동 진단**에서는 특정 행동의 확률과 조건 간 차이를 본다. 이 값을 정답률로 해석하지 않는다. 성향이 관측돼도 규칙을 내부적으로 어떻게 표현하는지 알 수 없다.
4. **실전 승률**은 [대전 평가](strategy.md)로 별도 보고한다. 자연 국면의 잦은 행동과 인위적으로 균형을 맞춘 희귀 문제를 총점으로 섞지 않는다.

### 종반 문제 구성

각 유형은 평가용 160단위, 개발용 40단위다. 서로 다른 두 색을 고르는 20가지 순서에 같은 수의 변형을 배정했다. 쌍 문제는 이전에 한 장을 버렸는지 등록했는지만 바꾼다. 현재 손패와 합법 수가 같아야 하고, 두 조건의 최적 행동 집합은 겹치지 않아야 한다.

| 유형 | 무엇을 바꾸거나 확인하나 | 정답 |
|---|---|---|
| rank | 같은 색에 낼 수 있는 숫자가 둘 | 더 큰 숫자로 종료 |
| repeat_wager | 투자 카드만 놓인 원정에 추가 투자 가능 | 0점인 버리기로 추가 손실 회피 |
| open | 해당 색을 이미 열었는지 변경 | 새 원정이면 버리고 열린 원정이면 등록 |
| multiplier | 투자 카드 한 장 유무 | 작은 숫자가 두 배가 될 때만 선택 전환 |
| bonus | 숫자 9가 7번째 또는 8번째 | 다른 색 10점과 9점 또는 29점 비교 |
| bonus20 | 같은 변화, 다른 색 투자 1장 | 20점과 비교 |
| bonus27 | 같은 변화, 다른 색 투자 2장 | 27점과 비교 |

Top1은 최대 확률 동률일 때 최소 행동 ID를 택한다. 쌍마다 양쪽 모두 맞혀야 성공이다. 균등 정책은 모든 합법 수가 동률이라 비교표에서 Top1을 생략한다. 확률 선택의 쌍 정답률은 두 국면에서 독립 표본을 뽑을 때의 정답 확률 곱을 평균한다. JSON의 off_hits, on_hits, unchanged, reversed_wrong_way는 각 조건의 정답 수, 동일 행동을 유지한 쌍 수, 정반대로 바꾼 쌍 수다. top1_wilson95는 생성 문제 단위의 근사 구간이다. 같은 틀에서 생성된 문제 간 의존성이나 학습 시드 변화는 반영하지 않는다.

### 성향과 짝지은 진단

- **개설**은 양측 첫 차례에 색별 숫자 합 1~10, 11~19, 20 이상과 투자 0장, 1장을 교차한다. 분모는 해당 손패가 나온 색별 기회이고 분자는 해당 색을 등록할 확률의 합이다. 숫자 장수와 다른 색의 경쟁도 영향을 준다.
- **순서, 버리기, 회수**는 두 후보에 공통으로 가능한 배치 또는 인출만 비교한다. 각 후보에 할당한 확률을 후보 쌍별로 구해 국면 안에서 평균한 뒤 국면 간 평균한다. 다른 수에 남은 확률도 있어 두 값의 합은 1보다 작을 수 있다.
- **템포**는 마지막 라운드 덱 2~6장, 버림 더미 두 색 이상에서 같은 판에 앞선 라운드 기록을 이식한다. 총점 차가 +10과 −10, +30과 −30일 때 덱을 뽑는 확률 차이를 구한다. 양쪽의 선공과 전체 수순이 합법이어야 한다.
- **견제**는 내가 못 쓰는 숫자 k에 대해 상대 원정 최고 숫자가 k−1에서 k+1이 될 때 그 카드를 버릴 확률이 얼마나 늘어나는지 잰다. 상대 점수도 바뀐다. 가능한 부분집합에서 k+1에서 k+3으로 바꿔도 생기는 변화량을 차감한 threshold_delta를 함께 본다. 두 진단의 delta_se는 원본 경기 단위로 묶은 표준오차다. 같은 경기에서 나온 여러 수를 독립 경기로 세지 않는다.

자연 국면 JSON에는 [기존 종반 계산기](../scripts/strategy_exact.py)가 제공하는 세부 지표도 있다. final_one_guarantee는 최악 응수에서 잃는 보장값의 하한이고 final_two_stock은 덱을 뽑는 선택 안에서의 차이다. 실제 상대에게 반드시 지는 수라는 뜻은 아니다.

## 실행

[기존 CPU 컨테이너 환경](strategy.md)을 사용한다. Docker에서 uv로 실행하며 GPU와 새 학습이 필요 없다. 루트에서 다음 명령을 사용한다.

```bash
bash scripts/strategy_bench.sh build --split dev
bash scripts/strategy_bench.sh build --split test
bash scripts/strategy_bench.sh verify
bash scripts/strategy_bench.sh infer --model uniform
bash scripts/strategy_bench.sh score --model uniform
bash scripts/strategy_bench.sh infer --model f --checkpoint runs/tmp/cuda-rYHZnz/state.bin
bash scripts/strategy_bench.sh score --model f
bash scripts/strategy_bench.sh compare
```

기본값은 dev다. 평가 시 infer, score, compare에 각각 `--split test`를 붙인다. verify는 두 세트가 모두 있어야 한다. 기본 출력은 `runs/tmp/lc-v1/{dev,test}`이며 STRATEGY_ROOT로 바꿀 수 있다. 비교표는 comparison.md, 상세 보고서는 report-모델명.json에 저장된다. 같은 모델명으로 다시 실행하면 기존 결과가 대체된다. 추론 후에는 score를 다시 실행한다.

### 다른 모델이나 탐색 정책 제출

- 입력은 inputs.npz 한 파일로 제한한다. obs는 현재 플레이어의 501차원 관측, carry는 이전 라운드 누적 점수 차, mask는 길이 96의 허용 행동이다. 카드 ID 오름차순으로 손패 슬롯을 정렬한다. 행동 ID는 `12 × 슬롯 + 6 × 버리기 여부 + 인출처`다. 인출처 0은 덱, 1~5는 색별 더미다. 덱 인출 강제 문제도 제공된 마스크를 그대로 따른다.
- 제출은 원래 행 순서로 정규화한 N×96 확률 행렬이다. 결정론적 정책은 선택한 한 칸에 1을 넣는다. 다른 행이나 정답 파일을 참조하지 않는다. 순서가 섞인 정적 관측이라 전체 수순이나 덮인 더미 순서가 필요한 탐색은 추가 어댑터가 필요하다. F용 CUDA 탐색은 아래의 정적 관측 변환기를 사용한다.
- 아래 예는 NumPy로 외부 정책을 제출하는 형식이다. `policy`는 사용자가 연결하는 함수다. identity에는 모델 해시와 탐색 예산, 난수 설정 등 재현에 필요한 정보를 기록한다.

```python
from pathlib import Path
import json
import numpy as np

root = Path("runs/tmp/lc-v1/dev")
manifest = json.loads((root / "manifest.json").read_text())
with np.load(root / "inputs.npz", allow_pickle=False) as data:
    prob = policy(data["obs"], data["carry"], data["mask"])
np.savez_compressed(root / "pred-custom.npz", prob=prob,
                    inputs=manifest["inputs"], identity="custom-v1-seed0")
```

이후 `bash scripts/strategy_bench.sh score --model custom`과 compare를 실행한다. 버전별 입력·채점 해시는 [고정 규격](../configs/strategy-v1/)과 비교한다. 잘못된 세트, 불법 행동 확률, NaN, 음수, 확률 합 오류를 거부한다. 해시는 제출자가 행을 잘못 섞거나 정답을 참조한 사실까지 검출하지는 못한다.

### 향후 비교 원칙

개발용 결과로 설정을 고르고 평가용을 보기 전에 모델과 주 지표를 고정한다. 공개 평가용을 반복해 튜닝했다면 별도의 미공개 시드로 다시 확인한다. 같은 정책의 여러 체크포인트는 독립 시드가 아니다. 구조의 효과를 주장하려면 학습량과 입력을 통제하고 독립 시드로 비교한다. 사람 수준을 논하려면 동일한 정보와 종료 제약에서 사람의 정답률, 실수 비용과 참여자 간 변동도 수집해야 한다.

## CUDA 탐색으로 F 평가

F PPO3000의 [네 가지 탐색 예산 비교](results/scratchpad/2026-12-30-f-strategy-search/README.md)를 재현할 때는 다음 명령을 실행한다. 두 GPU를 동시에 쓰며, 각 작업이 잠금을 잡고 Docker에서 실행된다. CPU 평가 환경은 위와 같다.

```bash
tmux new-session -d -s f-search-bench 'bash scripts/strategy_search.sh runs/tmp/cuda-rYHZnz/state.bin'
```

스크립트가 새로 만든 runs/tmp/search-v1-*/test 폴더에 comparison.md, breakdown.json, 모델별 보고서, search.npz를 쓴다. search.npz에는 섞인 입력 행 순서로 후보 행동 네 개, 세 표본 크기에서의 점수 차 합계, 네 조건의 결정이 들어간다. f000은 CUDA 정책 1위, f032·f128·f512는 행동당 32·128·512개 가상 배분을 쓴다. 네 정책 모두 결정론적 선택을 한 칸에 1로 제출하므로 비교표의 확률 선택 열은 같은 결정을 다시 집계한다.

현재 손패, 공개 카드, 공개된 상대 손패와 버림 더미 맨 위, 단계, 누적 점수로 국면을 복원한다. 현재 행동자의 501차원 관측을 모두 다시 계산해 원본과 비교한다. 관측에서 순서를 알 수 없는 더미 아래 카드들은 가상 배분별로 섞고, 상대가 내 손패에서 어떤 카드를 기억하는지 알 수 없어 첫 국면에서는 전부 비공개로 놓는다. 이후 더미에서 가져간 카드는 공개 상태를 유지한다. 시뮬레이션 중에는 각자 자기 시점의 관측을 쓴다. 실제 대국처럼 모든 공개 수순을 보존한 탐색과 차이가 생길 수 있다.

## 초반에 같은 숫자 두 장 중 어느 색을 여는가

[빨강 4 사례](results/scratchpad/2026-12-31-red-four.md)에서 파생한 추가 진단이다. 기존 v1 문제와 별도로 실행한다. F의 첫 선택과 그 선택 이후의 라운드 점수 차를 구분한다.

- 첫 수에 투자 카드를 내고 상대는 다른 색 3을 낸다. 둘 다 덱에서 뽑는다. 내 두 번째 수에서 투자한 색 4·5·6·10, 상대가 연 색 10, 미개설 두 색에 같은 숫자 k, 그중 한 색에만 높은 숫자 h가 있다.
- k는 3~6, h는 7~10, 미개설 색은 10가지 조합이다. 각 조합에서 h의 색을 두 미개설 색 사이에서 맞바꾼다. 총 160쌍이다. 각 쌍에서 손패 외의 미지 카드도 같은 두 카드 ID를 맞바꿔 배분을 대응시킨다.
- alone은 k 한 장만 있는 쪽에 k를 내는 수, backed는 k와 h가 있는 쪽에 k를 내는 수, continue는 투자한 쪽에 4를 내는 수다. 각 수의 전체 정책 확률과 Top1을 집계한다. backed_any_p는 h를 바로 내는 경우도 포함한다.
- 각 국면의 보이지 않는 카드 50장을 균등하게 섞어 128개 배분을 만든다. 같은 배분에서 세 수를 각각 강제하고 덱에서 뽑은 뒤 양쪽 모두 F Top1으로 이번 라운드를 끝낸다. margin은 내 점수에서 상대 점수를 뺀 평균이다. paired_sd는 배분별 backed와 alone 점수 차의 차이에 대한 표본 표준편차다.
- 상대가 3을 낸 의도는 추론하지 않는다. 이 결과는 한 정책으로 이어 뒀을 때의 진단이며 최적 전략의 정답률이 아니다.

```bash
JAX_PLATFORMS=cpu uv run python scripts/strategy_support.py runs/serve/f3000/state.bin runs/tmp/support
```
