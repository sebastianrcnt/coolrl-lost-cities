# 실험 실행 원칙

학습과 평가는 Docker 컨테이너에서 실행한다. GPU 작업은 접속이 끊겨도 이어지도록 호스트의 Pueue 대기열이나 tmux에서 GPU별 공유 잠금을 잡고 진행한다. Pueue는 자기 대기열의 작업만 알기 때문에 잠금은 그대로 필요하다. NVIDIA GPU 두 장은 같은 서버에 있고 번호가 실행 환경에 따라 달라질 수 있으므로 UUID를 확인한다. 라데온은 [Linux 및 WSL2 실행법](../rocm/README.md)을 따른다.

모든 학습은 시드, 코드, 입력, GPU, 이미지와 커널 설정을 고정해 재현한다. JAX에서는 [독립 실행 비교](../rocm/README.md#결정론과-검증)로 시간 외 지표 및 최종 상태를 확인한다. CUDA의 검증 절차는 아래와 같다. 실행 중 하드웨어나 커널 선택이 바뀐 결과는 별도 조건으로 보고한다.

| GPU | UUID | 그 컴퓨터의 저장소 루트에 있는 잠금 파일 |
|---|---|---|
| RTX 3090 | `GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46` | `.compute.lock` |
| RTX 3060 Ti | `GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e` | `.compute.gpu0.lock` |
| 라데온 RX 9070 XT | – | `.compute.lock` |

색 토큰 모델의 PPO1000 한 번은 전용 커널로 RTX 3090에서 약 8분, 라데온에서 약 14분, RTX 3060 Ti에서 약 16분 걸린다.

```bash
# 라데온
tmux new-session -d -s train 'bash rocm/run.sh scripts/train.py --config 설정.yaml >runs/tmp/train.log 2>&1'
# CUDA 커널 빌드. 앞 인자는 jax.ffi.include_dir()이고 COLORS_CUDA에 결과 경로를 준다
bash cuda/colors.sh JAX_INCLUDE_DIR /절대경로/colors.so
# color_uniform: 액터만 평균을 쓴다. CUDA는 두 커널을 COLORS_CUDA=uniform.so:colors.so로 함께 준다
bash cuda/colors.sh JAX_INCLUDE_DIR /절대경로/uniform.so -DUNIFORM
# 라데온의 color_uniform: 평균을 쓰는 액터와 어텐션을 쓰는 크리틱 모두 전용 커널로 돈다
UNIFORM=1 bash rocm/run.sh scripts/train.py --config 설정.yaml
```

## 이름을 붙여 실행하고 남길 것 표시하기

새 GPU 실행은 [runs.py](../scripts/runs.py)로 Pueue에 넣는다. 이름과 목적이 없으면 시작하지 않는다. 설정, 명령, 커밋, 시각, 성공 여부는 `runs/tmp/이름/run.json`에 남고 출력은 `log`에 쌓인다. `{config}`는 `artifact_root`를 그 폴더로 바꾼 설정 사본이다.

```bash
# 라데온
uv run python scripts/runs.py start price-s11 --why "미래 엔트로피 없이도 보상형만큼 빠른가" --gpu radeon --config 설정.yaml -- \
  bash rocm/run.sh scripts/train.py --config {config} --snapshots 300 1000
# NVIDIA 서버. 그룹 이름은 3090과 3060이다
COLORS_CUDA=runs/tmp/colors.so uv run python scripts/runs.py start price-s13 --why "..." --gpu 3090 --config 설정.yaml -- \
  bash cuda/jax.sh 3090 scripts/train.py --config {config} --snapshots 300 1000
pueue status          # 대기열. pueue log 번호, pueue restart 번호
# 남길 실행: runs/keep으로 옮기고 docs/kept-runs.md에 적는다. 중간 모델은 --updates로 고른 것만 옮긴다
uv run python scripts/runs.py keep price-s11 --why "논문 표 3"
uv run python scripts/runs.py stale   # 2주 넘은 폴더 목록. 지우지 않는다
```

코드는 작업을 넣을 때가 아니라 시작할 때의 것을 쓴다. 대기 중에 `src/`를 바꾸면 결과에 영향을 준다. 지울 폴더는 목록을 보고 사람이 정한다.

임시 실행은 `runs/tmp/`에 두고 실험 결과는 `docs/results/`에 날짜별로 기록한다. `runs/archive/`에는 새 결과를 쓰지 않는다.

탐색 실험은 `docs/results/scratchpad/`에 기록한다. 네이티브 CUDA 학습 실험은 매번 비트 재현성도 확인한다. 같은 학습 조건과 시드의 기준 파일이 있으면 `cmp`로 최종 `state.bin` 전체를 비교한다. 기준이 없으면 [네이티브 실행 가이드](../cuda/README.md)의 `REPEAT=1`로 독립 재실행한다. 재개 실험에서는 시작 체크포인트와 추가 학습 횟수도 맞춘다. 시간과 처리량은 비교 대상에서 제외하고, 1회 시간과 검증까지 걸린 시간을 구분한다.

[PPO 100회 첫 측정](results/2026-12-27-ppo100.md)은 로컬 Docker 환경에서 진행했다. [이전 실행 가이드](../archive/2026-12-27-pre-docker/docs/run.md)는 과거 실험을 조회할 때 참고한다.
