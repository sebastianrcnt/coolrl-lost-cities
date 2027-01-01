# Strategy benchmark for the color transformer, 2026-12-31

**The strongest transformers do not solve the eight-card bonus either.** After 3,000 updates, seeds
1 and 3 pick the 9 as the eighth card in 159 and 158 of 160 positions. They solve both halves of a
pair in 1 and 4 of 160.

The [benchmark's](../../../strategy-bench.md) test set was rebuilt with the same three hashes. The
stored F PPO3000 file reproduced every value of its
[earlier report](../2026-12-30-strategy-bench-v1/README.md) to rounding, except the hash of the
prediction file. Deep Sets G and C reproduced the
[five-seed pair means](../2026-12-31-six-ppo1000/README.md) of 3.8 and 2.8 for the bonus. No model
was trained for this note.

Each cell counts correct top choices out of 160 as off / on / both. The bonus applies in "on".

| Model | Opening cost | Wager | Bonus vs 10 | Bonus vs 20 | Bonus vs 27 |
|---|---:|---:|---:|---:|---:|
| Transformer 3,000, seed 1 | 160/62/62 | 60/154/58 | 2/159/1 | 148/25/13 | 158/10/8 |
| Transformer 3,000, seed 3 | 159/72/71 | 53/157/51 | 6/158/4 | 119/69/28 | 148/24/12 |
| Deep Sets G 3,000 | 160/117/117 | 106/123/73 | 25/151/16 | 90/96/28 | 132/46/20 |
| Deep Sets F 3,000 | 160/98/98 | 101/151/93 | 4/158/2 | 87/87/14 | 141/37/18 |
| Transformer 1,000, MLP critic, seed 1 | 160/66/66 | 76/130/52 | 8/160/8 | 52/137/30 | 65/138/43 |
| Transformer 1,000, MLP critic, seed 2 | 159/90/90 | 114/116/70 | 5/160/5 | 100/144/84 | 61/153/54 |
| Transformer 1,000, MLP critic, seed 3 | 159/34/34 | 37/113/11 | 3/160/3 | 17/156/13 | 37/147/25 |

- With 10 points on the other card the transformers take the 9, with 27 they take the other card.
  They weigh the other card but rarely whether the 9 is the seventh or eighth.
- This is not absolute. One transformer with the MLP critic solves 84 of 160 pairs against 20.
- The two final transformers are level with G in play but solve fewer opening and wager pairs.
- In natural final positions they err in 0.7 and 1.2% of finishing moves, G in 1.0%.

[All 26 models](results.csv). The color-critic run `critic1000-s1` had collapsed in training.
G and F at 3,000 updates are one file each. The transformers differ in critic, round cut and
number of updates, so the table does not isolate the critic's effect. The confirmation set of the
[one-sided study](../2026-12-31-one-sided-pairs/README.md) was not scored.

`scripts/strategy_bench.py infer --checkpoint` now accepts an update folder of a JAX run.
