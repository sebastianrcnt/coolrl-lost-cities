# 실험 계획 목차

계획은 학습이나 채점 전에 쓰고, 이후 바뀐 점은 각 문서의 변경 기록에만 더한다. 결과는 오른쪽 문서에 있다.

| 계획 | 질문 | 결과 |
|---|---|---|
| [sequential-halving](sequential-halving.md) | 자가대국 PPO가 Pepels 방식 탐색과 겨룰 만한가 | [결과](../results/2027-01-02-sequential-halving/README.md) |
| [lcss-v2.2](lcss-v2.2.md) | 누가 상대여도 정답인 문제만 남기면 결론이 그대로인가 | [결과](../results/2027-01-02-lcss-v2.2/README.md) |
| [mmd](mmd.md) | MMD가 PPO보다 나은가, 무작위성을 보상으로 주면 다른가 | [결과](../results/2027-01-02-entropy-mmd/README.md). 어텐션 없는 모델의 3,000회는 진행 중 |
| [colors-lambda](colors-lambda.md) | 어텐션 없는 색 토큰 모델에서도 λ 0.60이 좋은가 | [결과](../results/2027-01-02-colors-lambda/README.md) |
| [halving-lcss](halving-lcss.md) | 대국에서 지는 탐색이 전략 시험은 푸는가 | [결과](../results/2027-01-02-halving-lcss/README.md) |
| [attention-or-mean](attention-or-mean.md) | 어텐션이 평균보다 나은가, 같은 장비에서 PPO3000까지 | [3,000회](../results/scratchpad/2027-01-01-attention-or-mean/README.md), [새 시드 1,000회](../results/2027-01-02-attention-check/README.md) |
| [bonus-balanced](bonus-balanced.md) | 장수로 풀 수 없는 국면을 겪으면 점수를 비교하는가 | [결과](../results/scratchpad/2027-01-01-bonus-balanced/README.md) |
| [bonus-forget](bonus-forget.md) | 노출을 멈추면 배운 것을 잊는가 | [결과](../results/scratchpad/2027-01-01-bonus-balanced/README.md) |
| [bonus-mean-and-dose](bonus-mean-and-dose.md) | 평균 모델도 배우는가, 적게 섞어도 남는가 | [결과](../results/scratchpad/2027-01-01-bonus-balanced/README.md) |
| [bonus-exposure](bonus-exposure.md) | 8장 보너스를 못 배우는 것이 경험 부족 때문인가 | [결과](../results/scratchpad/2026-12-31-bonus-exposure/README.md) |
| [lcss-v2](lcss-v2.md) | 사람과 모델이 함께 푸는 객관식 시험 | [결과](../results/scratchpad/2027-01-01-lcss-v2/README.md) |
| [lcss-early](lcss-early.md) | 초반(덱 30장 이상) 문제를 만들 수 있는가 | 중단, v3로 |
| [lcss-v3](lcss-v3.md) | 증명과 명백한 원칙으로만 정답을 정하는 시험 | [검사 뒤 v2.2로](../results/2027-01-02-lcss-v2.2/README.md) |
| [hidden-pairs](hidden-pairs.md) | 보이지 않는 카드의 추론이 답을 바꾸는가 | [결과](../results/scratchpad/2026-12-31-hidden-pairs/README.md) |
| [one-sided-pairs](one-sided-pairs.md) | 한쪽만 채점하면 고정 습관이 통과하는가 | [결과](../results/scratchpad/2026-12-31-one-sided-pairs/README.md) |
| [one-sided-extra-seeds](one-sided-extra-seeds.md) | 위 결과가 새 시드에서도 반복되는가 | [결과](../results/scratchpad/2026-12-31-one-sided-extra-seeds/README.md) |
| [six-ppo1000](six-ppo1000.md) | 6개 구조를 5시드로 비교 | [결과](../results/scratchpad/2026-12-31-six-ppo1000/README.md) |
| [overnight-seeds](overnight-seeds.md) | 단일 시드 스윕의 추가 시드 | [결과](../results/scratchpad/2026-12-31-seeds/README.md) |
| [gamma-above](gamma-above.md) | γ가 1보다 크면 어떤가 | [결과](../results/scratchpad/2026-12-31-gamma-above/README.md) |
| [gamma](gamma.md) | 할인율 γ 비교 | [결과](../results/scratchpad/2026-12-30-gamma/README.md) |
| [meta-lambda](meta-lambda.md) | λ를 학습할 수 있는가 | [결과](../results/scratchpad/2026-12-30-meta-lambda/README.md) |
| [pure-strategy](pure-strategy.md) | 최소 관측만으로 어디까지 배우는가 | [결과](../results/scratchpad/2026-12-30-pure-strategy/README.md) |
| [gae-060-stability](gae-060-stability.md) | 중간 λ의 시드별 성능 | [결과](../results/scratchpad/2026-12-29-gae-060/README.md) |
| [gae-seed-dispersion](gae-seed-dispersion.md) | λ와 개설 행동의 시드 간 편차 | [결과](../results/scratchpad/2026-12-29-gae-pairs/README.md) |
| [gae-investment](gae-investment.md) | λ와 투자 시점 | [결과](../results/scratchpad/2026-12-29-gae-five/README.md) |
