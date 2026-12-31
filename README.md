# Lost Cities 자가대국 연구

카드 게임 Lost Cities를 자가대국 PPO로 학습시키고, 강한 에이전트가 **국면을 보고 판단하는지 습관대로 두는지**를 검사한다.

## 지금까지 확인한 것

- **실전은 강하다.** 색 토큰 트랜스포머 PPO3000은 규칙 봇 V4를 83%, V5를 58% 이긴다. [학습과 커널](docs/results/scratchpad/2026-12-31-round-cut-and-cuda-kernels.md)
- **그런데 조건이 바뀌어도 답을 바꾸지 않는 문제가 많다.** 8장 보너스 문항을 한쪽만 채점하면 98~100%지만, 같은 국면에서 장수만 바꾼 쌍으로 채점하면 0~6%다. [모델 8개의 비교](docs/results/2026-12-31-color-ablation-and-bench.md), [한쪽 채점의 문제](docs/results/scratchpad/2026-12-31-one-sided-pairs/README.md)
- **보너스 국면을 자주 겪게 하면 이 쌍은 풀지만 장수 세기로 푼다.** 7번째 카드여도 9가 나은 문제는 2%만 맞혔고 V4전 승률은 81%에서 약 41%로 떨어졌다. [보너스 노출 실험](docs/results/scratchpad/2026-12-31-bonus-exposure/README.md)
- **어텐션 없이 평균만 써도 PPO1000에서는 더 강했다.** 3시드이고 두 조건의 GPU와 커널이 달랐다. [비교](docs/results/2026-12-31-color-ablation-and-bench.md)

## 진행 중인 실험

| 질문 | 계획 |
|---|---|
| 장수 세기로 풀 수 없는 국면을 겪으면 점수를 비교하는가 | [bonus-balanced](docs/plans/bonus-balanced.md) |
| 같은 장비에서 PPO3000까지 학습해도 평균이 어텐션보다 강한가 | [attention-or-mean](docs/plans/attention-or-mean.md) |

## 평가

| 도구 | 재는 것 |
|---|---|
| [통합 평가 가이드](docs/evaluation.md) | 대전 승률, 점수 차, 플레이 성향 |
| [LCSS v2](docs/lcss.md) | 국면별 판단. 사람과 모델이 같은 4지선다를 푼다 |
| [전략 벤치마크 v1](docs/strategy-bench.md) | 이전 판단력 시험. 쌍 문항의 원본 |
| [숨은 정보 쌍](docs/results/scratchpad/2026-12-31-hidden-pairs/README.md) | 보이지 않는 카드의 추론 |

## 저장소 안내

| 위치 | 내용 |
|---|---|
| [src/lost_cities_jax](src/lost_cities_jax) | 게임, 모델, PPO, 규칙 봇 |
| [configs](configs) | 학습 설정과 고정한 시험 문제. 현재 모델은 [borealis-colors.yaml](configs/borealis-colors.yaml) |
| [scripts](scripts) | 지금 쓰는 학습, 평가, 분석 도구. 끝난 실험은 [scripts/past](scripts/past/README.md) |
| [cuda](cuda/README.md), [rocm](rocm/README.md) | NVIDIA와 라데온용 커널과 실행 환경 |
| [web](web) | 브라우저 대국, 국면 보기, LCSS v2 웹 시험 |
| [formal](formal/README.md) | Lean 증명 |
| [docs/plans](docs/plans/README.md), [docs/results](docs/results/README.md) | 실험 계획과 주제별 결과 목차 |

학습은 [실행 가이드](docs/run.md)를 따른다. 로그와 체크포인트는 Git에 넣지 않는다.

## 이전 기록

[Docker 전환 전 연구](archive/2026-12-27-pre-docker/README.md)와 [Borealis 이전 프로젝트](legacy/pre-borealis/README.md)를 보존한다. 그 문서의 `runs/<경로>`는 현재 로컬의 `runs/archive/2026-12-27-pre-docker/<경로>`다.
