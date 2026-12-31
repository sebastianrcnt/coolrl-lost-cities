# Color transformer without move history, 2026-12-31

Six tokens: one per color and one global. Width 128, 2 blocks, 4 heads of 32, 311,296 actor
weights. It sees the same 501 values as the MLP actor and no past moves. Shared weights make it
equivariant to swapping colors. The critic is the same 3x512 MLP in every run.
Config: `configs/borealis-colors.yaml` (GAE lambda 0.60, 512 games x 256 plies, 1,000 updates).

Each block is pre-norm attention followed by a pre-norm MLP (128 to 256, ReLU, back to 128), both
with residual connections. There are no biases, positional encodings or learned norm parameters.
This is a stack of Set Transformer self-attention blocks without inducing points or pooling:
color tokens score their own cards, and the global token scores drawing from the deck.

Like the MLP, the model does not see past moves or the order of discarded cards below the top.
The pile order is public and affects what a draw uncovers, so it is a real loss of information.

## Strength

8,192 matches against V4 and against the MLP of the same seed and update, 1,024 against V5.
Values are match wins in percent with the evaluation's paired error estimate.

| Seed | Update | A vs V4 | MLP vs V4 | A vs MLP |
|---:|---:|---:|---:|---:|
| 1 | 250 | 49.9 ± 1.0 | 34.8 ± 1.0 | 57.5 ± 1.0 |
| 1 | 500 | 69.4 ± 0.9 | 44.4 ± 1.0 | 71.0 ± 0.9 |
| 1 | 750 | 72.6 ± 0.9 | 54.2 ± 1.0 | 67.4 ± 0.9 |
| 1 | 1000 | 74.7 ± 0.9 | 61.3 ± 1.0 | 63.4 ± 1.0 |
| 2 | 250 | 52.8 ± 1.0 | 27.5 ± 0.9 | 66.6 ± 1.0 |
| 2 | 500 | 68.4 ± 1.0 | 45.8 ± 1.0 | 71.9 ± 0.9 |
| 2 | 750 | 73.4 ± 0.9 | 54.5 ± 1.0 | 67.5 ± 0.9 |
| 2 | 1000 | 74.6 ± 0.9 | 60.7 ± 1.0 | 62.2 ± 1.0 |
| 3 | 250 | 57.8 ± 1.0 | 29.4 ± 0.9 | 71.0 ± 0.9 |
| 3 | 500 | 70.6 ± 0.9 | 52.2 ± 1.0 | 66.5 ± 1.0 |
| 3 | 750 | 72.8 ± 0.9 | 58.8 ± 1.0 | 64.1 ± 1.0 |
| 3 | 1000 | 74.2 ± 0.9 | 62.5 ± 1.0 | 61.5 ± 1.0 |

At update 1000, A wins 48.2 ± 2.8, 45.2 ± 2.7 and 48.1 ± 2.7% against V5 (seeds 1, 2, 3). The MLP
wins 33.5, 32.6 and 35.4%. A's lead over the MLP shrinks after update 500 in every seed.

**Longer training**, seed 1. The first 1,000 updates repeat the runs above exactly.

| Update | A vs V4 | MLP vs V4 | A vs MLP | A vs V5 | MLP vs V5 |
|---:|---:|---:|---:|---:|---:|
| 1000 | 74.7 ± 0.9 | 61.3 ± 1.0 | 63.4 ± 1.0 | 48.2 ± 2.8 | 33.5 ± 2.8 |
| 2000 | 79.4 ± 0.9 | 70.2 ± 1.0 | 59.1 ± 1.0 | 50.0 ± 2.8 | 42.1 ± 2.8 |
| 3000 | 74.9 ± 0.9 | 73.4 ± 0.9 | 50.6 ± 1.0 | 48.2 ± 2.8 | 49.1 ± 2.9 |

The row for 3000 does not compare two healthy runs. Around update 2814, A's self-play began to
stall: players drew from discard piles instead of the deck. Averages over 100 updates:

| Updates | Entropy | Plies per round | Draws from the deck |
|---|---:|---:|---:|
| A, 2700-2799 | 0.45 | 47.9 | 91.9% |
| A, 2900-2999 | 1.96 | 163.6 | 29.2% |
| MLP, 2900-2999 | 0.37 | 48.1 | 91.5% |

The stalling sits in the endgame. In 32,768 self-play plies per model, this share of plies discarded
a card and drew from a pile:

| Cards left in the deck | A, 2000 | A, 3000 | MLP, 3000 |
|---|---:|---:|---:|
| 9 or more | 0-1% | 0-1% | 0-1% |
| 4-5 | 1% | 65% | 0% |
| 3 | 1% | 3% | 1% |
| 2 | 36% | 98% | 17% |
| 1 | 14% | 27% | 10% |

A at update 3000 spent 57% of its plies with two cards left, mostly with no card to play on its open
expeditions. Drawing at two cards lets the opponent end the round, so waiting is a plausible choice
and nothing in the rules stops both players from waiting. That such plies then crowd out the rest of
the training data is a guess, and no remedy was tested. The 3,000 updates took 1,296 s for A and 603 s for the MLP.

**Four blocks** (573,440 weights, seed 1) are not stronger at 1,000 updates and take 675 s:

| Update | vs V4 | vs A, seed 1 |
|---:|---:|---:|
| 250 | 55.8 ± 1.0 | 58.9 ± 1.0 |
| 500 | 68.4 ± 0.9 | 49.4 ± 1.0 |
| 750 | 72.9 ± 0.9 | 49.1 ± 1.0 |
| 1000 | 72.0 ± 0.9 | 47.5 ± 0.9 |

They win 43.6 ± 2.6% against V5 at update 1000.

**B** differs from A in two settings at once: 2 epochs instead of 4, and a learning rate falling
linearly from 3e-4 to 3e-5. It learned never to open an expedition and won no evaluation match.
By update 50 it opened 0.002 colors per round. All three seeds of A avoided this. B has one seed,
so neither the cause nor how often it happens is known.

## Speed on a Radeon RX 9070 XT

| Benchmark, ms per update | Rollout | Update | Whole iteration |
|---|---:|---:|---:|
| Generic JAX | 243.5 | 453.2 | 829.5 |
| First fused kernels | 172.7 | 550.9 | 677.6 |
| Current kernels | 100.3 | 355.6 | 417.4 |
| MLP actor, for reference | 45.0 | 154.2 | 228.5 |

Run A took 433 s for 1,000 updates, including compilation. The MLP took 206 s.

- The compiler never pairs BF16 dot products, so the inner loop is assembly.
- Eight waves share each token and compute different outputs, because loading weights takes
  longer than using them.
- Weight gradients are 16 partial FP32 products, about half the net time of one BF16 product.
- Storing 64 bytes at once instead of 16 avoids evicting half-filled cache lines.

The rollout kernel matches the training kernels bit for bit. Logits differ from FP32 by 0.7%
(generic BF16: 0.6%). Two 20-update runs with one seed logged identical metrics, and so did the
788 updates of an interrupted copy of run A.

The four-block card transformer (61 tokens) takes 2,639 ms per update with the kernels in
`rocm/attention.hip`. Its goal was 800-1,000 ms.
Two 10-update runs with one seed logged identical metrics, for one block and for four.

## Number of parallel games

MLP, one seed, 100 updates, 8,192 matches against V4:

| Games x plies | Time | Win rate |
|---|---:|---:|
| 512 x 256 | 25.0 s | 14.7% |
| 2048 x 64 | 24.0 s | 12.7% |
| 8192 x 16 | 23.3 s | 11.3% |
| 2048 x 256, 4x data | 103.3 s | 22.3% |
| 8192 x 256 | out of memory | |

With 512 games, 250 updates take about 50 s and reach 34.8%.
