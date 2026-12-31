# "At least k" input columns for the MLP, 2026-12-31

`network.thermometers: true` appends 164 columns to the actor view (501 to 665): own and opponent
expedition tops (2-10, 90 columns), their wager counts (1-3, 30) and the deck (1-44, 44). They
repeat known information. `network.critic_thermometers: true` appends the same columns to the
critic view (681 to 845).

Plain MLP actor, GAE lambda 0.60, 512 games x 256 plies, 500 updates, seed 1, standard pile inputs.
The baseline is the existing run with the same settings and seed. Wins in percent with the
evaluation's paired error estimate, 8,192 matches against V4 and in direct play, 1,024 against V5.

| Update | Opponent | Actor only | Actor and critic | Baseline |
|---:|---|---:|---:|---:|
| 250 | V4 | 33.4 ± 1.0 | 32.9 ± 1.0 | 34.8 ± 1.0 |
| 500 | V4 | 47.2 ± 1.0 | 48.5 ± 1.0 | 44.4 ± 1.0 |
| 500 | V5 | 20.5 ± 2.4 | 22.2 ± 2.5 | 19.6 ± 2.3 |
| 250 | Baseline, direct | 50.1 ± 1.0 | 49.9 ± 1.0 | |
| 500 | Baseline, direct | 54.4 ± 1.0 | 53.4 ± 1.0 | |

Actor and critic against actor only, direct: 48.8 ± 1.0% at update 250 and 48.6 ± 1.0% at 500.
The value loss averages 0.0117 (actor only), 0.0116 (both) and 0.0116 (baseline) over updates
400-499, so the critic columns show no benefit.

Both runs beat the baseline at update 500 but not at 250. Baseline seeds alone range from 44.4 to
52.2% against V4 at update 500, so one seed cannot attribute the gain to the columns. Training took
113 s (actor only) and 118 s (both), against 105 s.
