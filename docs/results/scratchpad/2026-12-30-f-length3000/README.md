# 원정 장수 원핫 F의 PPO3000 재개 · 2026-12-30

원핫 F는 보너스에 따라 카드를 바꿔야 하는 문제를 더 많이 맞혔다. 실전에서 보너스를 더 많이 받거나 기존 F보다 강해졌다는 증거는 얻지 못했다.

## 500회 간격의 전략 판단

[원핫 F500](../2026-12-30-f-length/README.md)에서 2,500회를 더 학습했다. 아래는 첫 실행이며 각 칸은 **기본 F / 원핫 F**의 160쌍당 정답이다. 두 국면 모두 맞아야 한 쌍으로 센다. 원핫 F는 7장 원정에 9를 놓아 29점을 얻는 선택과 6장 원정에 같은 9를 놓아 9점을 얻는 선택을 구분하는 데 유리했다. 기본 F도 학습량을 늘렸지만 같은 수준에 도달하지 못했다.

| PPO | 보너스와 10점 | 보너스와 20점 | 보너스와 27점 | 투자 배수 | 원정 개설 |
|---|---:|---:|---:|---:|---:|
| 500 | 0 / 5 | 6 / 45 | 3 / 69 | 52 / 51 | 128 / 104 |
| 1000 | 0 / 31 | 5 / 71 | 6 / 108 | 85 / 46 | 116 / 98 |
| 1500 | 0 / 23 | 10 / 63 | 9 / 93 | 98 / 57 | 112 / 132 |
| 2000 | 3 / 8 | 2 / 37 | 2 / 71 | 97 / 57 | 104 / 110 |
| 2500 | 1 / 31 | 3 / 74 | 0 / 97 | 90 / 82 | 124 / 133 |
| 3000 | 1 / 52 | 17 / 73 | 9 / 92 | 88 / 73 | 102 / 142 |

PPO3000에서 원핫 가중치만 0으로 만들면 10·20·27점 대안에서 각각 3·6·5쌍으로 줄었다. 원핫 F의 투자 배수 정답은 기본 F보다 적었고, 개설 판단은 시점에 따라 순위가 바뀌었다. 이 문항들만으로 정확한 점수 계산 능력이나 대전 결과의 원인을 판정할 수 없다.

## V4·V5와 직접 대결

| PPO | V4전 기본 / 원핫 승률 | V5전 기본 / 원핫 승률 | V5전 보너스 획득률 기본 / 원핫 | 원핫의 기본 F3000 상대 승률 f1 / f2 |
|---|---:|---:|---:|---:|
| 500 | 71.73 / 71.09% | 42.48 / 42.68% | 8.30 / 7.94% | 36.56 / 36.68% |
| 1000 | 78.14 / 74.24% | 49.51 / 45.31% | 15.14 / 10.38% | 40.50 / 41.93% |
| 1500 | 80.92 / 80.00% | 57.71 / 54.00% | 16.89 / 16.47% | 45.98 / 47.17% |
| 2000 | 80.71 / 79.65% | 57.81 / 49.71% | 17.15 / 14.00% | 45.03 / 46.17% |
| 2500 | 81.46 / 80.11% | 59.08 / 54.59% | 17.74 / 16.54% | 47.18 / 47.16% |
| 3000 | 82.32 / 81.37% | 57.62 / 55.57% | 17.32 / 16.28% | 48.90 / 49.45% |

최종 원핫 F와 기본 F의 승률 차이는 V4전 −0.95 ± 0.99%p, V5전 −2.05 ± 3.61%p다. 두 구간 모두 0을 포함한다. 원핫 F의 V5전 평균 점수 차는 +8.84점, 기본 F는 +13.00점이었다.

[직접 대결의 원정 점수 분해](points.csv)는 세 라운드 전체 점수를 기보에서 다시 계산했다. 기본 점수는 숫자 합에서 개설 비용을 뺀 값이고, 투자 항은 배수로 증감한 추가 점수다. 첫 실행에서 f1 상대 평균 −1.94점 중 투자 항이 −1.43점, 보너스가 −0.51점이었다. f2 상대 평균 −0.07점은 기본 +0.53점, 투자 −0.44점, 보너스 −0.17점의 합이다. 반올림 전 점수로 검산했다.

## 재실행과 검증

첫 실행의 추가 2,500회 업데이트 시간은 715.15초, 빌드와 두 실행 합계는 1,432.74초였다. 원래 PPO500의 SHA256이 일치하는 것을 확인해 같은 파일에서 재개했다. 마지막 미니배치 손실 로그는 607회부터 달랐고 [저장한 다섯 시점](checkpoints.csv) 모두 바이트 비교에 실패했다. 학습 스크립트는 두 파일을 저장한 후 비교 실패로 종료 코드 1을 반환했다. 첫 실행 PPO3000의 CUDA와 JAX 검증은 512개 국면에서 최빈 합법수 차이 0건, 최대 기울기 절대 오차 3.81×10⁻⁶이었다.

반복 PPO3000의 보너스 정답은 10·20·27점 대안에서 4·41·55쌍이었고 투자 61쌍, 개설 103쌍이었다. 직접 대전 승률은 f1 상대 47.44 ± 0.94%, f2 상대 48.14 ± 0.93%였다. 첫 실행의 48.90 ± 0.92%, 49.45 ± 0.91%보다 낮았다. 같은 시드의 두 파일이며 결과에 따라 더 좋은 파일을 선별하지 않았다. V4·V5전은 첫 실행에 대해서만 평가했다.

[별도 160세트씩의 장수 비교](threshold.csv)에서도 27점 대안에 대해 자기 9를 고른 평균 확률은 현재 원정이 5·6·7장일 때 기본 F 16.0→14.7→21.9%, 원핫 첫 실행 26.7→26.1→91.3%, 반복 47.2→45.1→83.9%였다. 7장일 때의 선택 변화는 두 파일에서 보였다. 10점 대안에서는 반복 파일이 6장부터 97.4%로 9를 골라 보너스 유무를 거의 구분하지 못했다.

## 실험 조건과 판독법

[원핫 F500](../2026-12-30-f-length/README.md)의 SHA256을 대전 기록과 대조하고 가중치·Adam·게임·난수 상태를 복구했다. RTX 3090 한 장에서 시드 0, λ 0.60, 기존 학습률 0.0003과 엔트로피 계수 0.01로 2,500회를 더 진행했다. 기존 F는 [원래의 첫 실행](../2026-12-30-sets-remaining/README.md)을 주 비교에 사용했다. 두 모델 모두 보조 손실이 없다. 기존 F는 첫 500회를 3060 Ti에서, 원핫 F는 3090에서 진행했다. 독립 시드 반복이 없어 다른 시드에 대한 결론을 낼 수 없다.

- [문제별 집계](fixtures.csv)는 직접 종료하는 합법수 중 최빈 행동을 평가했다. 마지막 덱 한 장에서 다른 색의 대안은 고정하고 한 색의 9가 일곱 번째(9점)와 여덟 번째(29점)가 되는 두 수순을 비교했다. 10·20·27점 대안 각각 160쌍이다. 쌍의 두 수를 모두 맞혀야 정답이다. 보너스 외에도 투자 배수로 최선 카드가 바뀌는 문제와 신규 원정 개설 손실 때문에 등록과 버림을 바꿔야 하는 문제를 풀렸다. 더미에서 뽑아 연장하는 수는 채점하지 않았다. masked는 원핫 F의 장수 입력만 껐을 때의 진단이며 학습 분포 밖의 입력이다.
- [대전](arena.csv)은 RTX 3060 Ti에서 행동 키 2026122702로 합법수 확률에 따라 샘플링했다. 각 경기는 세 라운드다. 배분 시드 2026122701로 V4전 4,096개, V5전 512개 배분에서 두 좌석을 맞바꿨다. 기존에 평가한 기본 F500·F3000과 원핫 F500은 저장된 대전을 사용하고 파일 해시와 점수 집계를 확인했다. 평균 점수 차는 경기 단위, 개설 수와 보너스 획득률은 라운드 단위다. 무승부를 승률 분모에 포함했다.
- [직접 대결](direct.csv)은 원핫 F 각 시점을 두 기본 F3000 파일(f1, f2)과 각각 같은 4,096개 배분에서 좌석을 바꿔 8,192경기씩 진행했다. 두 파일은 같은 시드의 재실행이라 독립 표본으로 합치지 않는다. 모든 ±는 배분별로 두 좌석 결과를 평균한 뒤 구한 95% 근사 구간 반폭이다. V4·V5 승률 차이는 동일한 배분끼리 대응시켰다. 학습 변동이나 다중 비교는 반영하지 않았다.

## 재현

아래 경로는 저장소 기준 상대 경로다. f500과 length500은 기존 두 PPO500 폴더, f는 기본 F의 PPO3000 재개 폴더, root는 아래 학습 로그 첫 줄에 표시되는 원핫 F 재개 폴더다. 평가 환경은 [CUDA 가이드](../../../../cuda/README.md)를 따른다.

```bash
tmux new-session -d -s length3000 "TRAIN_GPU=3090 DEEP_SETS=9 SETS_KERNEL=reference GAE_LAMBDAS=0.60 SAVE_EVERY=500 REPEAT=1 bash cuda/run.sh --resume '$length500/state.bin' 2500 0"
# 학습 완료 후
a=$(mktemp -d runs/tmp/length3000-XXXXXX)
mkdir -p "$a"/{state,repeat,direct}
ln -sr "$root" "$a/trainer"
ln -sr "$f/state.bin" "$a/direct/f1.bin"
ln -sr "$f/repeat.bin" "$a/direct/f2.bin"
ln -sr "$root/repeat.bin" "$a/direct/repeat3000.bin"
for step in 500 1000 1500 2000 2500 3000; do
  suffix=.update$step
  if [[ $step == 3000 ]]; then suffix=; fi
  for name in F length; do
    dir="$a/$name$step"
    mkdir -p "$dir"
    src="$f"
    if [[ $name == length ]]; then src="$root"; fi
    p="$src/state.bin$suffix"
    if [[ $step == 500 ]]; then
      src="$f500"
      if [[ $name == length ]]; then src="$length500"; fi
      p="$src/state.bin"
    fi
    ln -sr "$p" "$dir/sets.bin"
    if [[ $step == 500 || $name$step == F3000 ]]; then
      ln -sr "$src/arena" "$dir/arena"
    else
      for opp in v4 v5; do
        TRAIN_GPU=3060 RECORD_MOVES=sets SETS_UPDATE="$step" bash scripts/pure_arena.sh "$dir" "$opp"
      done
    fi
  done
  ln -sr "$a/length$step/sets.bin" "$a/direct/state$step.bin"
  for run in state repeat; do
    p="$a/length$step/sets.bin"
    if [[ $run == repeat ]]; then
      if [[ $step == 500 ]]; then continue; fi
      p="$root/repeat.bin$suffix"
    fi
    STRATEGY_ROOT="$a/$run" bash scripts/strategy_score.sh --sets-length "$a/$run" "$a/F$step/sets.bin" "$p" "$step"
  done
done
TRAIN_GPU=3060 RECORD_MOVES=length bash scripts/pure_arena.sh "$a/direct" state
if ! cmp -s "$root/state.bin" "$root/repeat.bin"; then
  TRAIN_GPU=3060 RECORD_MOVES=length bash scripts/pure_arena.sh "$a/direct" repeat
fi
STRATEGY_ROOT="$a" bash scripts/strategy_score.sh --sets-threshold "$a" "$f/state.bin" "$root/state.bin" "$root/repeat.bin" 3000
TRAIN_GPU=3060 DEEP_SETS=9 bash cuda/check_sets.sh "$root/state.bin"
JAX_PLATFORMS=cpu uv run python -m scripts.past.sets_length_report "$a" "$a/report"
```
