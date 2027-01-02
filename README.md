# Lost Cities 자가대국 연구

카드 게임 Lost Cities를 자가대국 PPO로 학습시키고, 강한 에이전트가 **국면을 보고 판단하는지 습관대로 두는지**를 검사한다.

## 지금까지 확인한 것

- **실전은 강하다.** 색 토큰 트랜스포머는 PPO1000에서 규칙 봇 V4를 약 81%, V5를 약 54% 이긴다(5시드). [노출 실험의 기준 모델](docs/results/scratchpad/2026-12-31-bonus-exposure/README.md)
- **탐색 없이도 탐색 봇을 이긴다.** 한 수에 1만 번 모의하는 Sequential Halving을 색 토큰 트랜스포머 PPO1000이 약 69% 이긴다(5시드). Pure MLP는 28%로 진다. [탐색과의 대전](docs/results/2027-01-02-sequential-halving/README.md)
- **승률과 전략 시험은 서로 대신할 수 없다.** 색 토큰 모델에게 경기의 99.3%를 지는 탐색 봇이 라운드의 마지막 한 수는 180쌍을 모두 풀고, 그 모델은 35% 푼다. 누가 상대여도 정답인 문제만 쓴 결과다. [LCSS v2.2](docs/results/2027-01-02-lcss-v2.2/README.md)
- **그런데 조건이 바뀌어도 답을 바꾸지 않는 문제가 많다.** 8장 보너스 문항을 한쪽만 채점하면 98~100%지만, 같은 국면에서 장수만 바꾼 쌍으로 채점하면 0~6%다. [모델 8개의 비교](docs/results/2026-12-31-color-ablation-and-bench.md), [한쪽 채점의 문제](docs/results/scratchpad/2026-12-31-one-sided-pairs/README.md)
- **무엇을 겪게 하느냐에 따라 배우는 것이 다르다.** 장수만 세도 풀리는 보너스 국면을 섞으면 장수 규칙을, 점수를 비교해야 풀리는 국면을 섞으면 비교를 배운다. 이미 잘 두는 정책에 섞으면 실전 승률도 유지되지만, 처음부터 섞으면 대부분 약해진다. [점수 비교 국면](docs/results/scratchpad/2027-01-01-bonus-balanced/README.md)
- **노출을 멈추면 잊는다.** 비교를 배운 다섯 시드 모두 노출 없는 자가대국 500회 만에 습관으로 돌아갔다. 노출을 계속하면 네 시드가 유지했고, 섞는 게임을 512개 중 16개에서 4개로 줄여도 같았다. 두 조건의 승률 차이는 보이지 않았다. 승률만 보면 이 차이를 알 수 없다. [같은 문서](docs/results/scratchpad/2027-01-01-bonus-balanced/README.md)
- **어텐션이 없는 쪽이 더 강하다.** 1,000회에서 색 토큰을 단순 평균하는 액터가 어텐션 액터를 54.3% 이긴다. 같은 GPU, 새 시드 열 개의 결과다. [어텐션 확인 실험](docs/results/2027-01-02-attention-check/README.md)
- **학습을 3,000회로 늘려도 강해지지 않았다.** 자가대국이 끝나지 않는 정체가 생기고 시드 차이가 커진다. [PPO3000 비교와 LCSS v2](docs/results/scratchpad/2027-01-01-attention-or-mean/README.md)

## 평가

| 도구 | 재는 것 |
|---|---|
| [통합 평가 가이드](docs/evaluation.md) | 대전 승률, 점수 차, 플레이 성향 |
| [LCSC v1 · Card Ordering](lcsc/v1/README.md#01-card-ordering) | 작은 카드부터 내는 원칙과 마지막 턴의 예외를 비교하는 레퍼런스 한 쌍 |
| [LCSC v1 · Basic](lcsc/v1/README.md#02-basic) | 빈 판에서 첫 손패를 보고 시작할 원정과 첫 카드를 고르는 단일 국면 |
| [LCSS v2.2](docs/results/2027-01-02-lcss-v2.2/README.md) | 마지막 한 수의 점수 계산. 누가 상대여도 정답인 4지선다 180쌍. 웹 시험은 이 중 24쌍 |
| [LCSS v2](docs/lcss.md) | 이전 국면별 판단 시험 |
| [전략 벤치마크 v1](docs/strategy-bench.md) | 이전 판단력 시험. 쌍 문항의 원본 |
| [숨은 정보 쌍](docs/results/scratchpad/2026-12-31-hidden-pairs/README.md) | 보이지 않는 카드의 추론 |

## 저장소 안내

| 위치 | 내용 |
|---|---|
| [src/lost_cities_jax](src/lost_cities_jax) | 게임, 모델, PPO, 규칙 봇 |
| [configs](configs) | 학습 설정과 고정한 시험 문제. 현재 모델은 [borealis-colors.yaml](configs/borealis-colors.yaml) |
| [scripts](scripts) | 지금 쓰는 학습, 평가, 분석 도구. 끝난 실험은 [scripts/past](scripts/past/README.md) |
| [cuda](cuda/README.md), [rocm](rocm/README.md) | NVIDIA와 라데온용 커널과 실행 환경 |
| [web](web) | 브라우저 대국, 국면 보기, LCSS v2.2 웹 시험 |
| [formal](formal/README.md) | Lean 증명 |
| [docs/plans](docs/plans/README.md), [docs/results](docs/results/README.md) | 실험 계획과 주제별 결과 목차 |

학습은 [실행 가이드](docs/run.md)를 따른다. 로그와 체크포인트는 Git에 넣지 않는다.

## 이전 기록

[Docker 전환 전 연구](archive/2026-12-27-pre-docker/README.md)와 [Borealis 이전 프로젝트](legacy/pre-borealis/README.md)를 보존한다. 그 문서의 `runs/<경로>`는 현재 로컬의 `runs/archive/2026-12-27-pre-docker/<경로>`다.
