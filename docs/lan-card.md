# LAN 또는 Tailscale에서 Card Head와 대국하기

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
