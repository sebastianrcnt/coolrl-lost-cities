# LAN 또는 Tailscale에서 대국하기

## Tailscale 상대 선택

메뉴 → 대전 상대에서 Pure MLP PPO1000(`?bot=pure1000`), Pure MLP PPO3000(`?bot=pure3000`), 기본 상대 F PPO3000을 선택한다. 같은 브라우저에서 상대마다 마지막 판을 따로 이어 둔다. 두 Pure 모델은 CPU에서 426개 관측으로 추론하고 브라우저에서 합법 수 확률에 따라 선택한다. 기보는 각각 `runs/records/pure1000/`, `runs/records/pure3000/`에 저장한다.

### 기본 상대 F PPO3000

[종반 탐색 비교](results/scratchpad/2026-12-30-f-late-search/README.md)에서 평균 점수 차가 가장 컸던 설정을 사용한다. 덱 11장 이상에서는 F의 Top1을 선택하고 10장 이하에서는 상위 네 행동에 같은 가상 배분 512개를 적용한다. 후속 수는 양쪽 모두 F의 정책에서 표본을 뽑아 라운드가 끝날 때까지 둔다. 관측에서 난수 키를 만들어 같은 국면에서 재시도할 수 있다. 실험에서는 경기 번호로 키를 만들었으므로 각 수의 결과까지 같다고 보장하지 않는다.

추론 요청은 현재 플레이어가 아는 카드 위치와 공개된 버림 더미 순서를 보낸다. 분석용 기보 요청은 별도이며 전체 상태를 `runs/records/f060-3000-stock10/`에 보관한다. 로그인 없는 HTTP이므로 Tailscale IPv4에만 바인딩한다. 3060 Ti의 Docker 작업자는 요청이 있을 때 시작해 90초간 요청이 없으면 종료한다. 대국 중 같은 GPU에 학습을 올리면 자원을 공유한다.

```bash
base="$PWD/runs/serve/f3000"
bash cuda/build_lan_search.sh "$base"
cp runs/tmp/cuda-rYHZnz/state.bin "$base/state.bin"
pure="$PWD/runs/serve/pure"
mkdir -p "$pure"
cp runs/tmp/pured/d60/state.bin "$pure/ppo1000.bin"
cp runs/tmp/cuda-IUAETO/state.bin "$pure/ppo3000.bin"
(cd web && VITE_LAN_CARD=1 VITE_LAN_UPDATES=3000 VITE_LAN_PURE=1 npm run build -- --outDir "$pure/site")
JAX_PLATFORMS=cpu uv run --frozen python -m scripts.serve_card_lan \
  --bind "$(tailscale ip -4)" --port 8791 --updates 3000 \
  --site "$pure/site" --pure-dir "$pure" --checkpoint "$base/state.bin" --search-binary "$base/lan_search" \
  --gpu GPU-6f065d8a-f148-1c17-de7b-6810d4a7277e --previous-card runs/tmp/cuda-4x7NqS/state.bin
```

현재는 사용자 서비스 lost-cities-tailnet.service에서 실행한다. 같은 포트에 중복 실행하지 않는다. --previous-card 옵션으로 기존 PPO10000 탭의 추론과 저장을 지원한다. 새 빌드와 이전 빌드는 진행 중인 대국의 브라우저 저장 키가 다르다.

### 실험: AI 힌트와 형세 분석

메뉴의 「실험 · AI 힌트와 형세 분석」을 켜면 나타난다. 기본은 꺼짐이며 `VITE_LAN_PURE=1` 빌드에서만 보인다. 모든 계산은 내 좌석의 공개 정보만 쓴다.

- 대국 중 「힌트 보기」를 한 번 누르면 이후 내 차례마다 Pure MLP PPO3000의 추천 수와 예상 최종 점수 차, F PPO3000의 추천 수가 자동으로 갱신된다. 접어 두면 새 계산을 멈추고 다시 펼치면 현재 국면을 분석한다. 덱 10장 이하에서는 F의 후보별로 가상 배분 512개의 평균 최종 점수 차(이번 라운드까지)를 표시한다.
- 복기: 장면별 예상 점수 차 그래프, 내가 둔 수의 추천 확률, 1순위와 확률 차가 30%p 이상인 수를 보여준다.
- 예상 점수 차는 Pure MLP PPO3000의 크리틱 값이다. 자가 대국 256판(시드 7)에서 최종 점수 차와의 상관은 1라운드 덱 30장 이상 구간 0.2, 2라운드 0.72, 3라운드 덱 30장 이상 구간 0.84, 덱 10장 이하 0.97이었다. 3라운드 매치로 학습했으므로 단판에서는 점수 차를 표시하지 않는다.

## 기존 Card Head 배포

전용 웹 빌드가 같은 서버의 CPU 액터를 호출한다. 기본 웹 빌드와 배포용 ONNX 파일은 그대로 쓴다. 이 서버는 인증이 없는 HTTP이므로 신뢰하는 로컬 네트워크에만 바인딩한다. 접속자는 모두 같은 체크포인트와 대국한다. 다른 사람도 접근 가능한 네트워크에는 노출하지 않는다.

## Tailscale에서 PPO10000과 대국하기

[대전 결과](results/scratchpad/2026-12-28-card10000.md)의 시드 0, λ 0.60 체크포인트를 사용한다. Tailscale IPv4 주소에만 바인딩한다. 브라우저에서도 같은 IP와 포트를 사용해야 서버의 Host 및 Origin 검사를 통과한다. 해당 주소에 접근할 수 있는 기기에는 별도 로그인이 필요 없다.

```bash
site="$PWD/runs/tmp/lan-card-10000"
(cd web && VITE_LAN_CARD=1 VITE_LAN_UPDATES=10000 npm run build -- --outDir "$site")
JAX_PLATFORMS=cpu uv run python scripts/serve_card_lan.py \
  --bind "$(tailscale ip -4)" --port 8791 --site "$site" --updates 10000 \
  --checkpoint runs/tmp/cuda-4x7NqS/state.bin
```

기보는 `runs/records/card060-10000/`에 저장한다. 진행 중인 게임과 전송 대기열도 PPO5000과 분리한다.

## LAN에서 PPO5000 실행

저장소 루트에서 아래처럼 실행한다. 주소는 서버의 LAN IPv4에 맞춘다. 모델은 시드 0, 공유 Card Head, λ 0.60, PPO5000 체크포인트를 사용한다. λ는 파일 헤더에 없으므로 실행 이력과 대조한다. 서버 시작 로그의 SHA-256이 기보의 `checkpoint`에 기록된다.

```bash
site="$PWD/runs/tmp/lan-card-site"
(cd web && VITE_LAN_CARD=1 npm run build -- --outDir "$site")
JAX_PLATFORMS=cpu uv run python scripts/serve_card_lan.py \
  --bind 192.168.0.235 --port 8791 --site "$site" \
  --checkpoint runs/tmp/cuda-4x7NqS/state.bin.update5000 \
  --legacy-checkpoint runs/tmp/cuda-NHWco4/state.bin
```

`--legacy-checkpoint`는 기존 PPO1000 탭과 미전송 기보를 위해 사용한다. 해당 기보는 `runs/records/card060-1000`에 보관한다. 새로고침 시 PPO5000 전용 저장 슬롯을 사용하므로 이전 상대와 진행 중인 게임은 열린 탭에서 마친다.

브라우저에서 바인딩한 IP와 포트로 접속한다. 시작은 3라운드이며 메뉴에서 한 라운드도 선택할 수 있다. 사용자 좌석은 0이고 AI는 1이다. 추론에는 기존 웹 관측 501개만 전달하고 브라우저가 합법 행동을 마스킹해 시드 기반으로 확률 선택한다. 기보 데이터는 추론 요청과 별도로 전송한다.

## 기록과 분석

- 메뉴의 이전 대국에서 같은 브라우저와 상대에 저장된 최근 100개 기보를 열 수 있다. 예전에 서버에 저장한 기보는 해당 수의 JSON 파일을 선택해 연다. 파일의 시드와 행동을 브라우저에서 재생하며 서버의 기보 목록은 공개하지 않는다.
- 복기는 양쪽의 수와 라운드 전환을 순서대로 보여준다. 좌우 방향키로 이동하고 Esc로 원래 대국에 돌아온다. 메뉴에서 되돌리기를 켜면 내 직전 수를 되돌리거나 복기 중 여기서 계속을 눌러 새 게임 ID로 분기할 수 있다. 분기 이후의 AI는 현재 선택된 상대다. 선택 취소는 아직 확정하지 않은 카드 선택만 지운다.

- 매 수 확정 시 브라우저가 기보를 로컬에 대기시킨 뒤 서버에 전송한다. 저장 확인 전까지 5초마다 재시도한다. 오프라인에서 창을 닫았다면 동일 브라우저에서 같은 주소를 다시 열면 된다. 사이트 데이터 삭제 시 미전송 기록이 사라질 수 있다.
- 서버의 `runs/records/card060-5000/<game>/<수번>-<이벤트 ID>.json`에 한 수당 한 파일을 저장한다. 새 게임 및 같은 시드로 재시작은 새 게임 ID를 만든다. 브라우저를 새로고침하면 기존 ID로 이어서 저장한다. 분기 후 첫 수부터 새 ID로 기록하고 이전 파일도 남긴다. 서버가 기보를 HTTP로 반환하는 기능은 없다.
- 각 JSON은 해당 수까지 확정한 행동 번호 전체인 `actions`, 직전 게임 상태 `before`, 플레이어, 낸 카드, 인출 출처와 뽑은 카드, 누적 점수, 완료 여부를 포함한다. `before`에는 분석용 비공개 손패와 덱 순서까지 들어간다. 저장 위치는 Git에서 제외한다. 기록은 브라우저가 제출한 자료이며 분석 전 재생 검증을 권장한다.
- 원하는 분기의 마지막 JSON을 선택하면 해당 시점까지 수순을 복구한다. 대국이 완료된 분기는 `done=true`다. 수번만으로 여러 분기를 합치지 않는다.

```bash
JAX_PLATFORMS=cpu uv run python scripts/replay_lan.py "$move_file" > moves.csv
```

CSV의 `round`와 `turn`은 1부터 센다. `player`는 행동자, `action`은 0~95의 행동 번호다. `card`와 `drawn`은 카드 ID다. `place`는 0이면 원정에 내기, 1이면 버리기다. `source`는 0이면 덱, 1~5이면 각 색의 버림 더미다. `human`과 `bot`은 해당 행동 직후 누적 점수다. `round_end`는 라운드 종료 시 1이다.

### LLM에 국면과 기보 전달하기

웹 대국과 복기에서 메뉴 옆 **국면 복사**를 누른다. 복사 창을 열 때 보던 장면이 기준이다. **국면 복사**는 선택한 수까지, **전체 기보 복사**는 그 뒤에 둔 수까지 포함하고 선택 지점을 ★로 표시한다. 두 형식에 **상대의 비공개 손패와 남은 덱 순서**가 들어간다. 복사한 내용은 대국 분석용이다. 브라우저가 자동 복사를 허용하지 않으면 텍스트를 직접 복사한다. 버튼 자체는 외부 LLM에 기보를 보내지 않는다.
