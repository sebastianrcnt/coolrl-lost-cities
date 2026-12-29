"""Single-model tinygrad PPO with the native Lost Cities CUDA environment."""

import argparse
import ctypes as ct
import os
from pathlib import Path
import time

import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes

B, T, M = 512, 256, 4096
N = B * T
ACTOR = (501, 512, 512, 512, 96)
CRITIC = (681, 512, 512, 512, 1)
BF, F32 = dtypes.bfloat16, dtypes.float32


def size(dims):
    return sum((d + 1) * e for d, e in zip(dims, dims[1:]))


PARAMS = size(ACTOR) + size(CRITIC)
STRIDE = (PARAMS + 127) // 128 * 128  # WStep in net.cuh


def forward(w, x, dims, start):
    layers = []
    for i, (d, e) in enumerate(zip(dims, dims[1:])):
        end = start + d * e
        kernel = w[start:end].reshape(d, e).cast(BF)
        bias = w[end : end + e]
        start = end + e
        if x.shape[1] != d:
            kernel = kernel.pad(((0, x.shape[1] - d), (0, 0)))
        layers.append((x, kernel, d))
        y = x.dot(kernel, dtype=F32)
        if i == 3:
            return y + bias, layers
        x = (y + bias.cast(BF).float()).relu().cast(BF).contiguous()


def backward(layers, dy):
    # Explicit BF16 deltas keep parameter gradients in FP32.
    grads = []
    for i in reversed(range(len(layers))):
        x, kernel, d = layers[i]
        delta = dy.cast(BF).contiguous()
        db = (dy if i == 3 else delta.float()).sum(0)
        # Split the long batch reduction so the GPU can work on eight
        # partial weight gradients at once. The scalar head is already small.
        if delta.shape[-1] > 1:
            a = x.reshape(8, -1, x.shape[1]).transpose(1, 2)
            b = delta.reshape(8, -1, delta.shape[1])
            dw = a.dot(b, dtype=F32).contiguous().sum(0)[:d]
        else:
            dw = x.T.dot(delta, dtype=F32)[:d]
        grads.extend((db, dw.flatten()))
        if i:
            prev = delta.dot(kernel.T, dtype=F32)
            dy = (x > 0).where(prev, 0)
    return list(reversed(grads))


def sample_losses(z, v, labels):
    mask = labels[:, :96] > 0
    lp = mask.where(z, -1e9).log_softmax(axis=1)
    chosen = (labels[:, 96:97] == Tensor.arange(96)).where(lp, 0).sum(1)
    ratio = (chosen - labels[:, 97]).exp()
    adv = labels[:, 98]
    policy = -(adv * ratio).minimum(adv * ratio.clip(0.8, 1.2))
    entropy = -(lp.exp() * lp).sum(1)
    error = (v.reshape(-1, 2) - labels[:, 99:101]).square().sum(1)
    return policy - 0.01 * entropy + 0.25 * error


def report_loss(z, v, labels):
    # Materialize the parallel per-row work before reducing to one scalar.
    return sample_losses(z, v, labels).realize().mean().realize()


def update(w, m, v, ax, cx, labels, correction):
    z, al = forward(w, ax, ACTOR, 0)
    values, cl = forward(w, cx, CRITIC, size(ACTOR))
    # Keep hidden activations alive across the output-gradient boundary.
    z.realize(values, *(x for x, _, _ in al[1:] + cl[1:]))
    loss = sample_losses(z, values, labels).mean()
    dz, dv = loss.gradient(z, values)
    # Only the output gradients are needed for the optimizer. Keep the
    # pre-step predictions for logging without reducing the loss every time.
    dz.realize(dv)
    parts = backward(al, dz) + backward(cl, dv)
    Tensor.realize(*parts)  # Keep the eight GEMMs out of the concat reduction.
    grad = Tensor.cat(*parts, Tensor.zeros(STRIDE - PARAMS)).contiguous().realize()
    norm = grad.square().sum().sqrt()
    g = grad * (0.5 / norm.maximum(0.5))
    m.assign(m * 0.9 + g * 0.1)
    v.assign(v * 0.999 + g.square() * 0.001)
    w.assign(w - 0.0003 * (m * correction[0]) / ((v * correction[1]).sqrt() + 1e-8))
    norm.realize(w, m, v)
    return z, values, norm


class Runner:
    def __init__(self, library, seed, lam, resume):
        # Initialize the driver context before the CUDA runtime allocates memory.
        if Device.DEFAULT != "CUDA":
            raise RuntimeError("Use DEV=CUDA")
        Device["CUDA"].synchronize()
        renderer = Device["CUDA"].renderer
        print(
            f"renderer={type(renderer).__name__} BF16_TC={any(tc.dtype_in == BF for tc in renderer.tensor_cores)}"
        )
        self.lib = lib = ct.CDLL(str(library.resolve()))
        ptr = ct.c_void_p
        lib.setup.argtypes = [ct.c_uint, ct.c_float, ct.c_char_p, ct.POINTER(ptr)]
        lib.setup.restype = ct.c_int
        for name in ("see", "minibatch", "play_turn", "value_input", "values"):
            getattr(lib, name).restype = None
        lib.play_turn.argtypes = lib.values.argtypes = [ct.c_int, ptr]
        lib.advantages.argtypes = [ptr]
        lib.save_state.argtypes = [ct.c_char_p, ct.c_int]
        lib.minibatch.argtypes = [ct.c_int, ptr]
        buf = (ptr * 7)()
        self.step = lib.setup(seed, lam, os.fsencode(resume) if resume else None, buf)
        if self.step < 0:
            raise RuntimeError("CUDA initialization or checkpoint restore failed")

        def borrow(i, shape, dtype):
            return Tensor.from_blob(buf[i], shape, dtype=dtype, device="CUDA")

        self.state = [borrow(i, (STRIDE,), F32) for i in range(3)]
        self.ax = borrow(3, (M, 512), BF)
        self.cx = borrow(4, (2 * M, 688), BF)
        self.labels = borrow(5, (M, 101), F32)
        self.correction = borrow(6, (2,), F32)
        self.policy = TinyJit(lambda w, x: forward(w, x[:B], ACTOR, 0)[0].contiguous().realize())
        self.value = TinyJit(
            lambda w, x: forward(w, x, CRITIC, size(ACTOR))[0].contiguous().realize()
        )
        self.learn = TinyJit(update)
        self.report_loss = TinyJit(report_loss)

    def rollout(self):
        lib = self.lib
        w = self.state[0]
        for t in range(T):
            lib.see(t)
            logits = self.policy(w, self.ax)
            lib.play_turn(t, logits.uop.buffer._buf)
        for start in range(0, N, M):
            lib.value_input(start, M)
            pred = self.value(w, self.cx)
            lib.values(start, pred.uop.buffer._buf)
        lib.see(T)
        lib.value_input(N, B)
        # The first 2*B rows are the bootstrap predictions.
        pred = self.value(w, self.cx)
        return lib.advantages(pred.uop.buffer._buf)

    def train(self):
        start = time.perf_counter()
        matches = self.rollout()
        rollout = time.perf_counter() - start
        print(f"rollout={rollout:.4f}s matches={matches}", flush=True)
        for epoch in range(4):
            for k in range(0, N, M):
                self.step += 1
                c = np.float32(1) / (
                    1 - np.array([0.9, 0.999], dtype=np.float32) ** np.float32(self.step)
                )
                # Reuse the same device buffer across all TinyJit calls.
                self.lib.minibatch(k, c.ctypes.data)
                z, values, norm = self.learn(
                    *self.state, self.ax, self.cx, self.labels, self.correction
                )
                if self.step == 1:
                    loss = self.report_loss(z, values, self.labels)
                    print("first loss", loss.item(), "norm", norm.item(), flush=True)
        last = self.report_loss(z, values, self.labels).item()
        if not np.isfinite([last, norm.item()]).all():
            raise ValueError("non-finite training result")
        print(
            f"update={self.step // 128} step={self.step} last_loss={last:.8f} seconds={time.perf_counter() - start:.5f}",
            flush=True,
        )

    def save(self, path):
        if self.lib.save_state(os.fsencode(path), self.step):
            raise RuntimeError("checkpoint save failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=Path("/out/bridge.so"))
    parser.add_argument("--output", type=Path, default=Path("/out/state.bin"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lam", type=float, default=0.60)
    args = parser.parse_args()
    if args.updates < 1 or not 0 <= args.lam <= 1 or not 0 <= args.seed < 2**32:
        parser.error("invalid update count, lambda or seed")
    if args.output.exists() or args.output == args.resume:
        parser.error("use a new output path")
    trainer = Runner(args.library, args.seed, args.lam, args.resume)
    for _ in range(args.updates):
        trainer.train()
    trainer.save(args.output)


if __name__ == "__main__":
    main()
