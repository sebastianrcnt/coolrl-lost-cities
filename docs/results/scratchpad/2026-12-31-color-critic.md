# Color-token critic, rising lambda and other changes to the color transformer, 2026-12-31

Base: [six-token color transformer](2026-12-31-color-transformer.md) with 2 blocks of width 128,
MLP critic, GAE lambda 0.60, 512 games x 256 plies, 131,072 moves per update. Wins in percent with
the evaluation's paired error estimate: 8,192 matches against V4 and in direct play, 1,024 against
V5. "Direct" is against the base model with the same seed and number of updates. The error does not
include differences between training seeds.

## Color-token critic, 1,000 updates

`critic: color` replaces the 681-input MLP critic with a second color transformer. Its token rows
add where the hidden cards of each color are. `mean` averages one score per token. `pool` feeds the
global token and the mean and maximum of the colors to an MLP with 256 hidden units.

| Critic | Seed | V4 | V5 | Direct | Base V4 | Base V5 |
|---|---:|---:|---:|---:|---:|---:|
| mean | 1 | 80.5 ± 0.8 | 53.9 ± 2.9 | 55.3 ± 1.0 | 74.7 | 48.2 |
| mean | 2 | 80.4 ± 0.8 | 56.9 ± 2.7 | 56.8 ± 1.0 | 74.6 | 45.2 |
| mean | 3 | 80.7 ± 0.8 | 53.4 ± 2.9 | 55.6 ± 1.0 | 74.2 | 48.1 |
| pool | 1 | 81.7 ± 0.8 | 55.7 ± 2.7 | 57.0 ± 1.0 | 74.7 | 48.2 |

All four runs beat V5 and their base model. `pool` has one seed, so it is not shown to be better.

**Training is less steady.** Rounds averaged more than 70 plies in 244-451 of updates 100-999, as
players drew from discard piles instead of the deck. The runs recovered by themselves before update
1,000, but a checkpoint from such a phase can be weak: seed 1 won 41.3% against V4 at update 500.
Base runs did not stall within 1,000 updates. At 500, seeds 2 and 3 already reached 73.9 and 78.4%.

A first version summed the six scores without a small initial scale. It never opened expeditions
and lost every match. Its value loss at update 0 was 1.18 on the RTX 3090, against 0.03.
A 150-update repeat on CUDA failed the same way, so the Radeon fault below is not the only cause.

**Radeon fault.** Critic values were wrong from position 87,381 (2^19 token rows) on when a rollout
was evaluated in one call, in the fused and the generic code. Plain BF16 products of that size were
correct in isolation, so the faulty operation is not identified. `critic_value` now works on 65,536
positions at a time, and 263,168 positions then agree between both codes within 0.0007. The first
version and a discarded `mean` run of seed 2 were affected. MLP critics stay below this row count.

Time for 1,000 updates: 814 s on the RX 9070 XT (base 433 s), 870 s on the RTX 3090 and 1,628 s
with `pool` on the RTX 3060 Ti. Seed 2 ran on the Radeon, seeds 1 and 3 on the 3090.

## Lambda from 0.60 to 0.80, seed 1, 3,000 updates

`gae_lambda_end: 0.80` with a linear rise between updates 1,000 and 2,000, MLP critic.

| Update | Opponent | Rising | Constant 0.60 |
|---:|---|---:|---:|
| 2,000 | V4 | 78.5 ± 0.9 | 79.4 ± 0.9 |
| 2,000 | V5 | 47.4 ± 2.8 | 50.0 ± 2.8 |
| 2,000 | Constant, direct | 48.6 ± 1.0 | |
| 3,000 | V4 | 79.7 ± 0.8 | 74.9 ± 0.9 |
| 3,000 | V5 | 52.3 ± 2.8 | 48.2 ± 2.8 |
| 3,000 | Constant, direct | 54.5 ± 1.0 | |

The constant run stalled near update 2,800 and did not recover before its end. The rising run
stalled at updates 1,050-1,200 (final rounds of 91 plies on average, lambda 0.61-0.64), recovered,
and stayed at 48-50 plies. One seed cannot prove that lambda caused the recovery.

## Wider token MLP, 1,000 updates

`color_ffn: 4` widens the MLP of each block from 256 to 512.

| Seed | V4 | V5 | Direct |
|---:|---:|---:|---:|
| 1 | 74.9 ± 0.9 | 47.2 ± 2.8 | 48.5 ± 0.9 |
| 2 | 75.1 ± 0.9 | 47.7 ± 2.8 | 50.7 ± 1.0 |
| 3 | 75.0 ± 0.9 | 46.2 ± 2.8 | 49.4 ± 1.0 |

No benefit. All three were trained on NVIDIA GPUs with the generic code, the base on the Radeon.

## Equal averaging instead of attention, seed 1, 500 updates

`color_uniform: true` gives every token the plain mean of all six values.

| Update | V4 | V5 | Direct |
|---:|---:|---:|---:|
| 250 | 49.8 ± 1.0 | | 46.6 ± 0.9 |
| 500 | 70.9 ± 0.9 | 42.0 ± 2.9 | 52.0 ± 1.0 |

The base won 69.4% against V4 at update 500. Choosing whom to attend to brought no visible gain by
then, which suggests that sharing weights between colors matters more. Longer runs are untested.
