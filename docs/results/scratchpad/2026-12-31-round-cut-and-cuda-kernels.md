# Cutting long rounds, and CUDA kernels for the color transformer, 2026-12-31

Follows [the color-token critic](2026-12-31-color-critic.md). Same settings: 512 games x 256 plies,
131,072 moves per update, lambda 0.60 unless noted. Wins in percent with the evaluation's paired
error estimate, 8,192 matches against V4 and in direct play, 1,024 against V5.

## Remedies for stalling, 1,000 updates

`round_cut: 100` replaces a match when its round reaches 100 plies, in training only. The critic's
value stands in for the rest. "Rising" is lambda 0.60 to 0.80 over updates 0-500. "Stalled" counts
updates after 100 with fewer than 63% of draws from the deck. "Direct" is against the color critic
without remedy and with the same seed.

| Method | Seed | Stalled | V4 | V5 | Direct |
|---|---:|---:|---:|---:|---:|
| None | 1 | 253 | 80.5 | 53.9 | |
| None | 3 | 245 | 80.7 | 53.4 | |
| Cut | 1 | 0 | 81.2 | 57.4 | 52.5 |
| Cut | 3 | 223 | 80.9 | 53.8 | 50.7 |
| Rising | 1 | 0 | 79.4 | 52.1 | 49.6 |
| Rising | 3 | 112 | 77.6 | 52.3 | 46.0 |
| Both | 1 | 0 | 79.1 | 53.5 | 49.1 |
| Both | 3 | 0 | 77.3 | 51.7 | 46.5 |

Errors are 0.8-0.9 (V4), 2.6-2.9 (V5) and 1.0 (direct). The early rise of lambda costs strength.
The cut does not, but it did not prevent the early stall of seed 3, where it replaced 589 matches
per update on average. Its gain over no remedy is within the errors.

## Cut, 3,000 updates

Seeds 1 (RTX 3090) and 3 (RX 9070 XT) continued exactly from update 1,000. Direct play is against
the 3,000-update actor with the MLP critic, which has seed 1 only and had stalled at its end.

| Update | Seed | V4 | V5 | Direct |
|---:|---:|---:|---:|---:|
| 2,000 | 1 | 82.4 ± 0.8 | 58.2 ± 2.8 | 54.4 ± 1.0 |
| 2,000 | 3 | 81.6 ± 0.8 | 56.1 ± 2.9 | 52.9 ± 1.0 |
| 3,000 | 1 | 83.1 ± 0.8 | 58.2 ± 2.8 | 61.3 ± 1.0 |
| 3,000 | 3 | 83.0 ± 0.8 | 57.8 ± 2.9 | 61.4 ± 1.0 |

The older actor won 74.9% against V4 and 48.2% against V5 at 3,000. Neither new run stalled after
update 1,000. `configs/borealis-colors.yaml` now cuts rounds at 100 plies.

## CUDA kernels

`cuda/colors.cu` runs whole passes of the actor and the critic. `cuda/colors.sh` builds it, and
training uses it when `COLORS_CUDA` names the library. Milliseconds per training iteration:

| GPU | Generic JAX | Kernels |
|---|---:|---:|
| RTX 3060 Ti | 1,512 | 900 |
| RTX 3090 | 835 | 489 |

`cuda/check_colors.py` compares values and gradients with FP32. Errors are at most 1.3 times those
of the generic BF16 code plus 0.002. Two runs of 40 updates from one seed gave identical weights
within one process on each GPU. Separate processes on the RTX 3090 gave four different results in
four starts. With `XLA_FLAGS=--xla_gpu_autotune_level=0` four starts agreed, so XLA's timing-based
choices are the likely cause. Set this flag when a run must repeat exactly. No full training run has used the kernels yet.

What mattered on the 3060 Ti, in ms per iteration:

- The first version took 1,714, longer than generic JAX. Its products alone would need about 250.
- A tensor core of this GPU does one m16n8k16 product in 18 cycles (33 T MAC/s in all). Memory
  delivers 425 GB/s. Most time went to neither, but to spilled registers and serial waits.
- An array indexed by a loop variable moved from registers to the stack. Avoiding this halved the
  forward pass (432 to 213).
- Rows in shared memory instead of registers: 1,442 to 1,196. This removed nearly all spills.
- Weight gradients read rows two steps ahead in crews of 8 warps: 304 to 196.
- Recomputing queries, keys, values and attention instead of storing them, and not reading back
  rows that are still at hand, reduced memory traffic.

- The backward pass sums the input's gradient in shared memory instead of global memory: 330 to 288.
- The embedding and the outputs are written in the order in which products read them: another 53.

The backward pass (288), weight gradients (196) and forward passes (210) still dominate.
