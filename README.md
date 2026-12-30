# Lost Cities 자가대국 연구

[통합 평가 가이드](docs/evaluation.md)에서 실전 성적, 플레이 성향, 전략 이해도의 계산 기준과 모델별 결과를 한눈에 볼 수 있다.

[γ와 λ 조합별 성적](docs/results/scratchpad/2026-12-30-gamma/README.md)에서 할인율을 낮추었을 때 원정 개설과 실전 점수 차가 어떻게 바뀌는지 비교한다.

[GAE λ 자동 조정 실험](docs/results/scratchpad/2026-12-30-meta-lambda/README.md)에서 전역 값, 학습 진행도, 게임 국면에 따라 λ를 학습한 결과를 비교한다.

[전략 벤치마크 v1](docs/strategy-bench.md)에서 종반 계산, 손패에 따른 개설, 상대 견제와 템포를 검사한다. [기준 모델 비교표](docs/results/scratchpad/2026-12-30-strategy-bench-v1/comparison.md)

[최소 관측 PPO의 5시드 결과](docs/results/scratchpad/2026-12-30-pure-five-seeds/README.md)에서 시드에 따른 변화와 종반 판단을 비교한다.

[최소 관측 MLP와 전략 평가](docs/results/scratchpad/2026-12-30-pure-strategy/README.md)에서 λ별 대전 결과, 종반 점수 계산, 손패와 상대에 대한 반응을 비교한다. [재현 방법](docs/strategy.md)과 [CUDA 성능 측정](docs/results/scratchpad/2026-12-30-pure-cuda.md)을 함께 기록했다.

[실험용 C++/CUDA 백엔드](cuda/README.md)는 RTX 3090에서 게임 시뮬레이션과 PPO 갱신을 실행한다.

[기본 MLP PPO](configs/borealis.yaml)는 Card Head 없이 Dense 연산에 BF16을 쓰고 가중치와 Adam 상태를 FP32로 유지한다. Docker에서 측정한 [100회 학습 시간](docs/results/2026-12-27-ppo100.md)을 기록했다.

## Docker 전환 전 기록

- [연구 개요](archive/2026-12-27-pre-docker/README.md)와 [실험 목록](archive/2026-12-27-pre-docker/docs/notes.md)
- [관측 오류 수정과 PPO 비교](archive/2026-12-27-pre-docker/docs/results/2026-12-18-openstudy-methods.md)
- [R-NaD 계획](archive/2026-12-27-pre-docker/docs/plans/03-rnad.md)과 [완료한 한 시드의 결과](archive/2026-12-27-pre-docker/docs/results/2026-12-27-rnad.md)
- [이전 실행 가이드](archive/2026-12-27-pre-docker/docs/run.md)와 [Borealis 이전 프로젝트](legacy/pre-borealis/README.md)

이전 문서와 로그에 기록된 `runs/<경로>`는 현재 로컬의 `runs/archive/2026-12-27-pre-docker/<경로>`에 있다. 로그와 체크포인트는 Git에 포함하지 않는다. 이전 실행 명령은 당시 환경의 기록이며 새 실험은 [실행 가이드](docs/run.md)를 따른다.
