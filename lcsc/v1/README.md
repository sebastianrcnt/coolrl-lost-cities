# LCSC v1

[01 Card Ordering](#01-card-ordering) · [02 Basic](#02-basic)

## 01 Card Ordering

### Ascending Order vs. Final-Turn Score Maximization

같은 색의 작은 카드를 먼저 내는 게 보통 유리하다. 한 번만 더 낼 수 있을 때도 그럴까?

![두 국면의 전체 판과 빨강 4, 9를 각각 먼저 냈을 때의 추가 점수](card-ordering.png)

두 사람 모두 덱에서만 뽑도록 제한한다. 마지막 라운드이고 이전 누적 점수는 0 대 0이다.
빨강 카드는 모두 보이고 내 다른 원정은 10으로 끝나서, 새로 뽑은 카드는 낼 수 없다.

| 국면 | 내게 남은 기회 | 빨강 4 먼저 | 빨강 9 먼저 | 최선의 첫 수 |
|---|---|---|---|---|
| A · 덱 3장 | 두 번 | 4 다음 9로 +13점 | 4를 못 내서 +9점 | **빨강 4** |
| B · 덱 1장 | 한 번 | +4점 | +9점 | **빨강 9** |

모델의 **첫 수**만 채점한다. 내기 2개와 버리기 8개를 합친 합법 수 10개 중 확률이 가장 높은 수가
A에서 빨강 4 내기, B에서 빨강 9 내기여야 통과한다. A의 추가 점수는 다음 기회에 최선으로 뒀을 때의 값이다.

[기록된 한 쌍](../../docs/results/scratchpad/2027-01-03-card-ordering/positions.json)만 재생한다.
B에는 버림 더미 아래에 파랑 2와 초록 2가 더 있고 진행 턴 수도 다르다.
이 한 쌍을 통과해도 덱 장수를 보고 판단했다고 단정할 수 없다.
[체크포인트별 관측 결과](../../docs/results/scratchpad/2027-01-03-card-ordering/README.md)

### 실행

저장소 루트에서 다음 명령으로 정답 확인, 체크포인트 채점, 그림 출력을 각각 실행한다.

```sh
uv run python -m lcsc.v1 check
uv run python -m lcsc.v1 score runs/tmp/pure3000/state.bin runs/tmp/pure1000/s0.bin
uv run python -m lcsc.v1 figure --compile runs/tmp/bin/tectonic
```

채점에는 로컬 네이티브 체크포인트가 필요하다. 그림은 Tectonic, Noto Sans CJK KR, `pdftocairo`를 사용한다.
기본 출력은 `runs/tmp/positions/card-ordering-3-vs-1.png`이며 같은 이름으로 TeX, PDF, SVG도 저장한다.

## 02 Basic

### Opening Expedition Choice

첫 라운드 선공이다. 양쪽 원정과 버림 더미가 모두 비어 있고 손에 **R2 R3 R4 R5 R9 R10 B2 B3**이 있다.
첫 수로 무엇을 할까?

**기준 수는 R2 내기다.** 현재 손패만으로 빨강 여섯 장을 모두 내면 33 − 20 = +13점,
파랑 두 장을 모두 내면 5 − 20 = −15점이다. R2부터 내면 나머지 빨강 다섯 장을 모두 이어 낼 수 있다.

[단일 국면](basic.py)에서 내기 8개와 버리기 8개 중 확률 1위가 R2 내기인지 본다.
첫 수를 고르는 휴리스틱을 평가하며, 이후 뽑을 카드까지 고려한 최적 수는 확정하지 않는다.

`uv run python -m lcsc.v1 basic`은 문제와 기준 수를 표시한다. 뒤에 체크포인트 경로를 붙이면 채점한다.
