# Showing the order of the discard piles to the MLP, 2026-12-31

`network.pile_order: true` writes 1/2, 1/3, ... from the top for buried discards instead of 1. The
top card keeps its own channel, so actor (501) and critic (681) inputs keep their sizes. The order
is public information that the standard inputs drop.

Plain MLP actor, GAE lambda 0.60, 512 games x 256 plies, 500 updates, seed 1. The baseline is the
existing run with the same settings and seed. Wins in percent with the evaluation's paired error
estimate, 8,192 matches against V4 and the baseline, 1,024 against V5.

| Update | Opponent | With pile order | Baseline |
|---:|---|---:|---:|
| 250 | V4 | 35.3 ± 1.0 | 34.8 ± 1.0 |
| 500 | V4 | 44.0 ± 1.0 | 44.4 ± 1.0 |
| 500 | V5 | 20.1 ± 2.3 | 19.6 ± 2.3 |
| 250 | Baseline, direct | 50.4 ± 1.0 | |
| 500 | Baseline, direct | 50.3 ± 1.0 | |

No effect is visible. Baseline seeds alone range from 44.4 to 52.2% against V4 at update 500, so
one seed cannot rule out a small effect. Longer training and the color transformer were not tested.
Training took 108 s, against 105 s for the baseline.
