"""Compare the tinygrad PPO loss and its derivatives with cuda/ppo.cuh."""

import ctypes as ct
from pathlib import Path

import numpy as np
from train import ACTOR, CRITIC, M, Runner, forward, sample_losses, size


def main():
    runner = Runner(Path("/out/bridge.so"), 0, 0.60, None)
    runner.rollout()
    runner.lib.minibatch(0, None)
    ref = runner.lib.reference_loss
    ref.argtypes = [ct.c_void_p] * 3
    ref.restype = None
    expected = np.empty(99 * M, np.float32)
    w = runner.state[0]
    logits, _ = forward(w, runner.ax, ACTOR, 0)
    values, _ = forward(w, runner.cx, CRITIC, size(ACTOR))
    # Exercise both on-policy and clipped ratios.
    for scale in (1.0, 8.0):
        z = (logits * scale).contiguous().realize(values)
        ref(z.uop.buffer._buf, values.uop.buffer._buf, expected.ctypes.data)
        loss = sample_losses(z, values, runner.labels).mean()
        dz, dv = loss.gradient(z, values)
        dz.realize(dv)
        reported = runner.report_loss(z, values, runner.labels)
        np.testing.assert_allclose(reported.item(), expected[98 * M :].mean(), atol=1e-6)
        np.testing.assert_allclose(dz.numpy().ravel(), expected[: 96 * M], atol=1e-8)
        np.testing.assert_allclose(dv.numpy().ravel(), expected[96 * M : 98 * M], atol=1e-8)
        print(f"CUDA loss and gradients OK at logit scale {scale}")


if __name__ == "__main__":
    main()
