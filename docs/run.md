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

[기본 설정](../configs/borealis.yaml)은 512게임 × 256수 × 1,000회다. GPU 학습은
공유 잠금을 사용한다. 여러 GPU가 있으면 먼저 CUDA_VISIBLE_DEVICES로 장치를 지정한다.

```bash
tmux new -s borealis
flock -n .compute.lock uv run --with 'jax[cuda12]' python scripts/train.py
```

각 실행은 `runs/` 아래에 설정(config.json), 지표(metrics.jsonl), 최근 체크포인트(latest)를 남긴다.
기본 학습기는 50회마다 latest를 교체한다. 중간 모델이 필요하면 다음 저장 전에 별도 경로에 보존한다.

## 학습 재개와 비교

A와 B는 같은 구조로 학습한 실제 실행 폴더명으로 바꾼다.

```bash
flock -n .compute.lock uv run --with 'jax[cuda12]' python scripts/train.py --resume runs/A/latest
uv run python scripts/train.py --eval runs/A/latest runs/B/latest --matches 4096
```

재개하면 가중치와 옵티마이저를 복원하고 새 환경에서 설정된 횟수만큼 추가 학습한다.
환경과 난수 상태는 복원하지 않는다. 다른 딜로 시작하려면 설정 파일을 복사해
run.seed를 바꾸고 --config로 지정한다. 새 실행의 로그는 업데이트 번호를 0부터 다시 센다.

--eval은 첫 모델 관점으로 4,096개 딜 세트를 자리 교대해 8,192매치를 평가한다.
CLI의 Wilson 구간은 개별 매치를 기준으로 계산한다. 연구용 분석에서는 같은 딜의
두 결과를 묶어 불확실성을 추정한다. [기준선 결과](results/2026-12-17-self-play.md) 참고.

## 웹 정책 변환

체크포인트에서 정책망만 추출한다. 웹에 포함된 ONNX로는 학습을 재개할 수 없다.

```bash
uv run --with onnx python scripts/export_onnx.py --checkpoint runs/A/latest --output runs/A/borealis.onnx
cd web
npm ci
npm test
npm run build
```

변환기는 JAX와 ONNX의 출력과 최선 행동을 비교한 뒤 ONNX와 JSON을 저장한다.
**--output을 생략하면 웹 원본을 덮어쓴다.** 기준선이 바뀌지 않도록 실험 모델은 별도 경로에 둔다.
