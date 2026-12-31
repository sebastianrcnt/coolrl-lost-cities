# Color transformer against Deep Sets, 2026-12-31

The [color transformer with cut rounds](2026-12-31-round-cut-and-cuda-kernels.md), seeds 1 and 3,
played the native CUDA Deep Sets actors directly: 8,192 matches on 4,096 deals with both seats
swapped, moves sampled from the policies. Values are our wins in percent, draws not counted as
wins. The paired error estimate is 1.0 for each match-up and excludes training variation. Deal seed
2026122701, action key 2026122702. As a check of the loader, G's first 3,000-update file scored
82.19% against V4, exactly as in its own record.

G pools the mean and maximum of the other four colors, C the mean of all five, F joins all five.
The networks also differ in critic: Deep Sets uses the 681-input MLP, ours a color transformer.
Only ours cut long rounds in training.

## 1,000 updates each, five Deep Sets seeds

| Ours | Rival | 1 | 2 | 3 | 4 | 5 | Mean | Lead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Seed 1 | G | 52.1 | 51.8 | 55.2 | 54.3 | 54.1 | 53.5 | +6.5 |
| Seed 3 | G | 51.4 | 49.5 | 52.9 | 53.9 | 53.0 | 52.1 | +4.8 |
| Seed 1 | C | 53.6 | 51.7 | 58.5 | 53.7 | 55.3 | 54.5 | +8.7 |
| Seed 3 | C | 51.8 | 50.8 | 57.3 | 52.8 | 54.6 | 53.5 | +6.7 |

## 3,000 updates each

The Deep Sets files are two runs each of training seed 0.

| Ours | G, first | G, repeat | F, first | F, repeat |
|---|---:|---:|---:|---:|
| Seed 1 | 49.3 | 55.9 | 51.9 | 51.1 |
| Seed 3 | 49.9 | 55.3 | 50.6 | 52.2 |

At 1,000 updates ours is ahead of both. At 3,000 it is level with the best Deep Sets file and ahead
of the repeat of G, which stalled at the end of its training. Deep Sets needs far less time: about
245 s for 1,000 updates of G in native CUDA on the RTX 3090, against about 490 s for ours with the
kernels.

`scripts/eval_actors.py RUN --bots --updates 3000 --native STATE...` repeats these matches.
