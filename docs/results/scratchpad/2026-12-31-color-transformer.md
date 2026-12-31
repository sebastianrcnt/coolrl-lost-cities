# Color transformer without move history, 2026-12-31

Six tokens: one per color and one global. Width 128, 2 blocks, 4 heads of 32, 311,296 actor
weights. It sees the same 501 values as the MLP actor and no past moves. Shared weights make it
equivariant to swapping colors. The critic is the same 3x512 MLP in every run.
Config: `configs/borealis-colors.yaml` (GAE lambda 0.60, 512 games x 256 plies, 1,000 updates).

## Strength

Seed 1 only. 8,192 matches against V4 and the MLP of the same seed and update, 1,024 against V5.
Percentages are match wins with the evaluation's paired error estimate.

| Update | A vs V4 | MLP seed 1 vs V4 | A vs MLP |
|---:|---:|---:|---:|
| 250 | 49.9 ± 1.0 | 34.8 ± 1.0 | 57.5 ± 1.0 |
| 500 | 69.4 ± 0.9 | 44.4 ± 1.0 | 71.0 ± 0.9 |
| 750 | 72.6 ± 0.9 | 54.2 ± 1.0 | 67.4 ± 0.9 |
| 1000 | 74.7 ± 0.9 | 61.3 ± 1.0 | 63.4 ± 1.0 |

At update 1000, A wins 48.2 ± 2.8% against V5. The three MLP seeds win 33.5, 32.6 and 35.4%
against V5 and 61.3, 60.7 and 62.5% against V4.

**B** differs from A in two settings at once: 2 epochs instead of 4, and a learning rate falling
linearly from 3e-4 to 3e-5. It learned never to open an expedition and won no evaluation match.
By update 50 it opened 0.002 colors per round. One seed cannot tell which setting caused this, or
whether A escapes the same trap with every seed.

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
