# Lost Cities 연구 작업 지침

- [연구 개요](README.md)와 [실험 계획](docs/plans/01-robustness.md)을 확인한다.
  계획과 관측 결과를 구분하고, 새 결과는 docs/results 아래에 날짜별로 기록한다.
- Python은 uv로 실행한다. 커밋 전에 `uv run ruff check .`와 관련 테스트를 실행한다.
  전체 검증은 `uv run pytest -q`로 수행한다.
- GPU 학습은 [실행 가이드](docs/run.md)에 따라 tmux에서 공유 잠금을 잡고 수행한다.
  임시 실행은 runs/tmp에 둔다. runs/archive는 변경하거나 삭제하지 않는다.
- 학습 로그와 체크포인트는 Git에서 제외한다. 배포용 ONNX와 JSON은 검증된 한 쌍으로 관리한다.
  모델 경로는 배포 기준 경로에 상대적으로 유지한다.
- 웹이나 배포 모델을 바꾸면 web에서 `npm test`와 `npm run build`를 실행한다.
- 별도 요청 없이 브랜치를 만들거나 원격에 푸시하지 않는다.
