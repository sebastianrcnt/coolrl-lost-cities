# Color Attention vs. Color Uniform (Color Critic, round_cut 100) and Strategy Benchmarks, 2026-12-31

Controlled 3-seed comparison (seeds 1, 2, 3; 1,000 PPO updates; $\lambda{=}0.60$, $\gamma{=}1.0$, `critic: color`, `round_cut: 100`) between the 6-token Color Transformer (`color_uniform: false`) and Uniform Color Mean Pooling (`color_uniform: true`), plus frozen strategy benchmark evaluations (`lc-strategy-v1` test and `hidden-pairs` test) for both 1,000-update arms and the existing 3,000-update Color Transformer (`cut-1`, `cut-3`).

**Hardware / kernel caveat:** Color Attention ran on the RTX 3060 Ti with `COLORS_CUDA` (`cuda/colors.cu`, `XLA_FLAGS=--xla_gpu_autotune_level=0`, ~15.5 min/seed). Color Uniform ran on the RTX 3090 with generic JAX (default XLA autotuning, ~14.1 min/seed) because `cuda/colors.cu` only supports `uniform: false`. Both arms used identical model dimensions (`width: 128`, `depth: 2`, `critic: color`), training budget, and `round_cut: 100`, but hardware and kernel paths differ; same-device generic JAX replication remains for future work.

## 1. Arena Strength (Update 1,000)

Paired-deal, seat-swapped 3-round matches: 8,192 matches (4,096 deals) for V4 and direct head-to-head; 1,024 matches (512 deals) for V5. Draws are included in the win-rate denominator. Deep Sets G (`others`) and C (`mean`) are the same-seed native CUDA PPO1000 checkpoints from `runs/tmp/six-20261231`.

| Model | Seed | V4 Win % | V4 Lead | V5 Win % | Direct vs Unif % | vs Deep Sets G % | vs Deep Sets C % | Stalled Updates* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Color Attention | 1 | 80.97 ± 0.82 | +59.50 | 55.18 ± 2.75 | 45.80 ± 0.99 | 52.34 ± 0.96 | 52.21 ± 0.98 | 0 / 900 |
| Color Attention | 2 | 81.19 ± 0.82 | +60.89 | 56.45 ± 2.90 | 46.77 ± 0.98 | 51.40 ± 0.96 | 51.81 ± 0.97 | 0 / 900 |
| Color Attention | 3 | 79.30 ± 0.85 | +54.96 | 52.44 ± 2.94 | 44.06 ± 0.98 | 51.92 ± 0.96 | 56.30 ± 0.98 | 29 / 900 |
| **Attention Mean** | **1–3** | **80.49** | **+58.45** | **54.69** | **45.54** | **51.89** | **53.44** | **9.7** |
| Color Uniform | 1 | 83.86 ± 0.76 | +66.92 | 59.47 ± 2.97 | +6.40 lead | 56.10 ± 0.97 | 56.71 ± 0.98 | 0 / 900 |
| Color Uniform | 2 | 84.12 ± 0.77 | +67.29 | — | +5.56 lead | 55.80 ± 0.97 | 56.53 ± 0.97 | 0 / 900 |
| Color Uniform | 3 | 81.86 ± 0.80 | +61.19 | — | +9.40 lead | 54.65 ± 0.96 | 58.19 ± 0.96 | 751 / 900 |
| **Uniform Mean** | **1–3** | **83.28** | **+65.13** | **59.47 (s1)** | **+7.12 ± 2.02** | **55.52** | **57.15** | **250.3** |

*Stalled updates: count of updates in 100–999 with `deck_draw_rate < 0.63`.

**Headline finding:** Replacing softmax self-attention with parameter-free uniform mean pooling across the 6 tokens (`color_uniform: true`) **outperformed** learned self-attention on **3/3 seeds**: +2.79 pp vs V4, **54.46% vs 45.54%** (+7.12 points lead) in direct head-to-head play, and larger margins over Deep Sets G (55.52% vs 51.89%) and C (57.15% vs 53.44%). Even at 1,000 updates, Color Uniform's V4 win rate (83.28% mean) matched or exceeded the 3,000-update Color Attention runs (83.1% / 83.0%).

## 2. Frozen Strategy Benchmarks (`lc-strategy-v1` Test & `hidden-pairs` Test)

All models were evaluated in FP32 (`jax_default_matmul_precision=highest`) on the exact frozen `lc-strategy-v1` test bank and `hidden-pairs` test bank.

| Model | Nat Err % | `rank` | `rep_w` | `open` (on/off) | `mult` (on/off) | `B10` pair (on/off) | `B20` pair | `B27` pair | `denial` pp | `hid A` sw/st (shift) | `hid B` sw/st (shift) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Color Attn 3k s1 | 0.72 | 45 | 160 | 62 (62/160) | 58 (154/60) | 1 (159/2) | 13 | 8 | +8.51 | 3 / 53 (+32.3) | 3 / 49 (+13.9) |
| Color Attn 3k s3 | 1.22 | 48 | 160 | 71 (72/159) | 51 (157/53) | 4 (158/6) | 28 | 12 | +9.22 | 4 / 40 (+21.0) | 1 / 28 (+9.4) |
| Color Attn 1k s1 | 0.90 | 52 | 160 | 70 (70/160) | 64 (113/105) | 9 (160/9) | 24 | 21 | +9.53 | 11 / 67 (+34.0) | 5 / 61 (+16.7) |
| Color Attn 1k s2 | 2.79 | 36 | 160 | 75 (75/159) | 65 (151/72) | 2 (160/2) | 21 | 7 | +10.38 | 7 / 50 (+32.8) | 0 / 45 (+11.9) |
| Color Attn 1k s3 | 4.33 | 8 | 160 | 17 (18/154) | 8 (130/12) | 0 (160/0) | 15 | 19 | +10.45 | 6 / 57 (+24.1) | 4 / 48 (+10.1) |
| **Attn 1k Mean** | **2.67** | **32.0** | **160.0** | **54.0** | **45.7** | **3.7 (100.0%/2.3%)** | **20.0 (12.5%)** | **15.7 (9.8%)** | **+10.12** | **8.0 / 58.0 (+30.3)** | **3.0 / 51.3 (+12.9)** |
| Color Unif 1k s1 | 1.37 | 87 | 160 | 82 (82/160) | 89 (149/99) | 0 (160/0) | 22 | 6 | +15.05 | 7 / 67 (+19.3) | 2 / 66 (+8.5) |
| Color Unif 1k s2 | 1.72 | 74 | 160 | 51 (51/160) | 49 (126/80) | 0 (160/0) | 19 | 45 | +23.99 | 6 / 46 (+25.7) | 4 / 52 (+8.0) |
| Color Unif 1k s3 | 3.39 | 61 | 155 | 52 (53/151) | 36 (103/65) | 1 (156/4) | 11 | 5 | +9.32 | 2 / 47 (+13.3) | 1 / 45 (+4.2) |
| **Unif 1k Mean** | **2.16** | **74.0** | **158.3** | **61.7** | **58.0** | **0.3 (99.2%/0.8%)** | **17.3 (10.8%)** | **18.7 (11.7%)** | **+16.12** | **5.0 / 53.3 (+19.4)** | **2.3 / 54.3 (+6.9)** |

**Key diagnostic observations:**
1. **Universal one-sided bonus illusion:** All 8 Color checkpoints (2 at 3k updates, 6 at 1k updates) scored **97.5–100.0% one-sided** on B10 while scoring **0.0–5.6% paired** (leaving 151–160/160 pairs unchanged).
2. **Diagnostic split between Uniform and Attention:** Color Uniform scored higher on `rank` (74.0 vs 32.0), `open` (61.7 vs 54.0), `multiplier` (58.0 vs 45.7), and `denial` (+16.1 vs +10.1 pp), whereas Color Attention exhibited substantially stronger hidden-card availability sensitivity on `hidden-pairs` (`A_shift` +30.3 vs +19.4 pp; `B_shift` +12.9 vs +6.9 pp) and far fewer stalled updates on seed 3 (29 vs 751).
