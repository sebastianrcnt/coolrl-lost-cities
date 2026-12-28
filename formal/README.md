# Lost Cities의 혼합전략 내시 균형

[절대적 악수와 내시 균형에서 제외되는 수](../docs/results/scratchpad/2026-12-28-absolute.md)에서 숨은 패 전체에 통하는 판정과 덱 두 장인 실제 국면을 다룬다.

[첫 수와 남은 덱 크기별 절대적 악수](../docs/results/scratchpad/2026-12-28-first-move.md)에서 경기 첫 수의 부재와 라운드 첫 수 이후 덱 1~43장 각각의 존재를 증명했다.

[게임 트리의 크기](../docs/results/scratchpad/2026-12-28-tree-size.md)에서 세 라운드의 합법 종료 경로와 전체 노드 수를 구분하고 상·하한을 증명했다.

[균형 경로에서 실제 행동이 갈리는 조건](../docs/results/scratchpad/2026-12-28-pure-path.md)에서 최선 대응과 균형 상대를 구분하고 두 셔플 종반의 순수 균형을 확인했다.

[순수전략 균형의 존재 조건](../docs/results/scratchpad/2026-12-28-pure-equilibrium.md)에서 양쪽 순수 균형과 한쪽 순수 균형의 존재 동치, 부존재 증명에 필요한 대응 전략의 조건을 정리했다. 존재 여부 자체는 미해결이다.

[원정의 손익과 경기의 점수 차](../docs/results/scratchpad/2026-12-28-strategy.md)에서 균형 개설 수의 범위, 보드별 악수 판정, 숨은 패에 따라 달라지는 최적 행동과 실제 모델 평가를 다룬다. [손익분기점과 종료 시점 계산기](../docs/results/scratchpad/2026-12-28-strategy/index.html)는 브라우저에서 바로 열 수 있다.

[합법적으로 도달 가능한 관측에서의 행동 차이와 0~5개 개설 정리](../docs/results/scratchpad/2026-12-28-lean-openings.md)

[원정 수 보장, 덱 1~8장의 최적 선택, 공개 카드로 계산한 손익분기점과 균형 경로](../docs/results/scratchpad/2026-12-28-lean-endgame.md)에서 각 정리의 조건과 반례를 정리했다. [실측 결과](../docs/results/scratchpad/2026-12-28-endgame-eval.md)는 별도로 관리한다.

[한쪽만 개설 상한을 둔 게임의 보장값과 88수 종료](../docs/results/scratchpad/2026-12-28-open-cap.md)에서 상한별 보장값의 단조성, 상한 5와 0의 값, 한쪽이 덱만 뽑을 때 400수 제한이 작동하지 않음을 증명했다. 상한 1~4의 값은 미해결이다.

[상한 4의 보장값 판정 조건](../docs/results/scratchpad/2026-12-28-cap-value.md)에서 최댓값의 달성과 양쪽을 4개로 제한한 게임을 통한 판정법을 증명했다.

Lean 4.29.0과 mathlib v4.29.0을 사용한다. elan이 설치된 환경에서 이 디렉터리로 이동해 실행한다.

```bash
lake exe cache get Mathlib.Analysis.LocallyConvex.Separation Mathlib.Analysis.Convex.StdSimplex Mathlib.Data.Fintype.Perm Mathlib.Tactic.DeriveFintype Mathlib.Tactic.Linarith Mathlib.Tactic.Ring Mathlib.Analysis.Real.Cardinality Mathlib.Order.Interval.Set.Infinite Mathlib.Analysis.SpecialFunctions.Exp Mathlib.Data.Finset.Sort
lake build
lake env lean Checks.lean
lake env lean LostCities.lean
```

마지막 명령은 정리의 공리 의존성을 출력한다. [실행 예제](Checks.lean)의 검사는 정리의 전제로 쓰이지 않는다.

## 게임 정의

[Rules.lean](LostCities/Rules.lean)은 카드 60장을 구별한다. 색마다 투자 카드 3장과 2~10이 한 장씩 있다. 각 라운드에서 순열의 첫 8장과 다음 8장을 각 좌석에 주고 나머지 44장을 덱으로 쓴다. 처음 손패는 정렬하고 인출한 카드는 방금 비운 슬롯에 둔다. 행동은 손패 8칸, 내기 또는 버리기, 인출처 6곳의 조합이다. 합법 코드는 그대로 실행하고 불법 코드는 같은 카드를 버리고 덱에서 뽑는 합법 행동의 별칭으로 처리한다. 이 성질은 `resolve_fixed`, `resolve_legal`로 증명한다. 빈 덱에서는 행동을 요청하지 않는다.

각 플레이어는 자신의 손패와 과거 공개 행동, 자신이 본 인출을 기억한다. 상대가 덱에서 가져간 카드의 정체는 숨긴다. 상대가 버린 카드 더미에서 집은 카드는 공개한다. `Plan`은 이 관측 이력을 행동으로 보내는 함수다. 불가능한 관측에서의 함수값은 결과에 영향을 주지 않는다. 이력의 인덱스는 3라운드와 라운드당 400턴으로 유한하다. 실제 대국은 덱 소진 시 해당 라운드를 조기 종료한다. 다음 라운드는 누적 점수가 높은 쪽이 시작하고 동점이면 공정한 동전을 쓴다.

[Game.lean](LostCities/Game.lean)은 매 라운드의 모든 순열과 동전 결과를 독립 균등하게 평균한다. 첫 좌석은 최종 누적 점수 차의 기댓값을 최대화하고 둘째는 최소화한다. 양측이 대국 전에 독립적으로 완전한 계획을 추첨한다. `IsNash`는 모든 일방적인 혼합전략 변경을 비교한다.

## 증명

[Minimax.lean](LostCities/Minimax.lean)에서 임의의 유한 비공집합 전략 공간과 실수 보수 행렬 M에 대해 증명한다. 두 혼합전략 x, y에서 각 순수전략 쌍 i, j에 대한 차이 (xᵀM)ⱼ − (My)ᵢ를 한 벡터로 모은다. 가능한 벡터의 집합은 콤팩트한 볼록집합이다.

이 집합이 음이 아닌 직교영역과 만나지 않는다면 엄격 분리 정리에 의해 모든 차이 벡터에 음의 값을 주는 선형함수가 존재한다. 직교영역 위에서 아래로 유계이므로 좌표 가중치 w는 모두 음이 아니다. 순수전략 쌍에만 적용하면 A w의 모든 좌표가 음수이며 A의 원소는 Mᵢₗ − Mₖⱼ이다. A는 반대칭이므로 wᵀAw = 0이지만, w가 음이 아닌 비영 벡터여서 wᵀAw < 0이기도 하다. 모순이다.

따라서 모든 차이가 동시에 음이 아닌 x, y가 존재한다. 두 부등식을 임의의 혼합전략으로 가중평균하면 내시 조건이 나온다. 이를 로스트시티의 실제 보수 함수에 대입한 정리가 `LostCities.exists_nash`다.

## 균형의 개수와 가치

[Infinite.lean](LostCities/Infinite.lean)은 관측의 자료형에 포함되지만 대국에서 불가능한 경우를 이용한다. 현재 라운드의 시작 손패가 기록되지 않은 관측에서만 두 종류의 행동을 지정한다. 어떤 카드 배치와 상대 전략에서도 실제 행동은 그대로다. 두 계획 분포를 임의의 비율 t와 1−t로 섞으면 특정 불가능한 관측에서 내기를 지정한 확률로 t를 복구할 수 있다. 따라서 서로 다른 t는 서로 다른 분포를 만든다. 양쪽이 독립적으로 이 변환을 적용해도 균형이 유지된다.

[Size.lean](LostCities/Size.lean)은 유한 개의 실수로 혼합전략을 표시할 수 있어 연속체가 상한임을 보인다. 이에 따라 `equilibrium_cardinality`는 균형 쌍의 개수를 정확히 실수의 기수로 확정한다. [Results.lean](LostCities/Results.lean)은 각 좌석별 최적 혼합전략 집합에도 같은 결론을 증명한다. 실제 대국에서 행동이 같은 전략을 하나로 묶은 뒤의 개수는 미해결이다.

[Symmetry.lean](LostCities/Symmetry.lean)은 각 라운드의 양측 첫 손패를 맞바꾸고 덱 순서를 유지하며 동점 추첨을 뒤집는다. 좌석과 기록 속 행동자 표시도 교환하면 모든 대국에서 점수 차의 부호가 반전된다. 이 변환은 자기 자신의 역함수라서 균등분포를 보존한다. [Fair.lean](LostCities/Fair.lean)에서 상대의 혼합전략을 좌석에 맞게 바꿔 복제하면 양측 모두 기대 점수 차 0을 얻는다는 점을 이용한다. 균형에서 이런 변경으로 이득이 생길 수 없으므로 기대 점수 차는 정확히 0이다. `cross_equilibrium`은 서로 다른 균형에서 한쪽씩 택해도 같은 결론을 보장한다.
