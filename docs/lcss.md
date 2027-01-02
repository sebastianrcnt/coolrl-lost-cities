# Lost Cities Strategy Suite v2 (LCSS v2)

> **지금 쓰는 시험은 [LCSS v2.2](results/2027-01-02-lcss-v2.2/README.md)다.** 누가 상대여도 정답인 마지막 한 수 180쌍이며, `uv run python -m scripts.lcss22 {check,score,report}`로 쓴다. 아래는 v2의 기록이다.

> **B 문항의 점수와 A+B 합계는 쓰지 않는다.** 정답을 V5의 규칙, Pure MLP, V4의 대국으로 정해 평가 대상이 정답을 만들었다. A 문항의 정답은 규칙으로 계산한 것이라 유효하다. 새 시험은 [v3 계획](plans/lcss-v3.md)에서 만든다.

국면을 보고 보기 네 개 중 가장 좋은 수를 고르는 객관식 시험이다. 사람과 모델이 같은 형식으로 푼다. 정의와 기준은 [계획](plans/lcss-v2.md), 문제 수와 검사는 [기록](results/scratchpad/2027-01-01-lcss-v2/README.md), 평가용 첫 채점은 [모델 14개의 결과](results/scratchpad/2027-01-01-attention-or-mean/README.md)에 있다. [v1](strategy-bench.md)은 옛 버전이며 점수를 서로 비교하지 않는다.

```bash
export JAX_PLATFORMS=cpu
uv run python -m scripts.lcss verify dev        # 해시, 수순, 정답 검산
uv run python -m scripts.lcss check             # 꼼수와 탐색 플레이어, 개발용
uv run python -m scripts.lcss score v4 이름=체크포인트   # 모델 채점, 개발용
uv run python -m scripts.lcss build dev         # 문제 다시 만들기, 수십 분
```

문제는 `configs/lcss-v2/{dev,test,human}.json`에 정답과 함께 들어 있다. `runs/tmp/pure3000/state.bin`은 다시 만들 때만 필요하다. score는 기본으로 개발용을 채점한다. 평가용(`--split test`)은 비교할 모델과 지표를 정한 뒤에 쓴다.

`scripts.lcss score --split test --output`의 결과들은 `uv run python -m scripts.lcss_report --compile TECTONIC 파일...`로 논문 양식 PDF가 된다.

## 웹 시험

```bash
uv run python -m scripts.lcss22 exam   # 평가용 180쌍에서 유형마다 8쌍, 모두 48문제
cd web && npx vite build -c vite.exam.config.ts
cd ../runs/tmp/lcss22-web && mv exam.html index.html
tmux new-session -d -s lcss 'python3 -m http.server 5220 --bind 0.0.0.0'
```

문제는 LCSS v2.2다. 모델이 푼 것과 같은 문제지만 표본이라, 비교할 때는 모델도 이 24쌍만으로 다시 센다. `scripts.lcss`와 `scripts.lcss3`의 `exam`은 옛 문제용이며 지금 화면과 맞지 않는다.

공개 게임의 빌드와 메뉴에는 들어가지 않는다. 답은 브라우저에만 저장된다. 보기를 고르면 바로 정답과 풀이가 나오고 답을 바꿀 수 없다. 앞 문제의 풀이를 보고 뒤의 짝 문제를 풀게 되므로, 저장한 결과에 `feedback: immediate`를 남긴다. 풀이를 보지 않는 모델의 점수와 나란히 비교하지 않는다. 정답은 내려받은 스크립트 안에도 들어 있다.

국면은 논문 그림과 같은 간단한 표로 그린다. 색은 옅은 바탕색으로 넣고 이름을 함께 적는다.
