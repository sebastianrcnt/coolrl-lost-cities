"""Validate the privileged 61-token critic and its CUDA gradients."""

import sys

import jax
import jax.numpy as jnp
import numpy as np


def value(w, obs, width=64, depth=1):
    def cast(x):
        return x.astype(jnp.bfloat16).astype(jnp.float32)

    def norm(x):
        return cast(x * jax.lax.rsqrt(jnp.mean(x**2, axis=-1, keepdims=True) + 1e-5))

    w = cast(w)
    cards = jnp.concatenate(
        [obs[:, :420].reshape(-1, 60, 7), obs[:, 501:681].reshape(-1, 60, 3)], axis=2
    )
    start = 681 * width
    card = jnp.einsum("bci,cid->bcd", cards, w[: 600 * width].reshape(60, 10, width))
    query = obs[:, 420:501] @ w[600 * width : start].reshape(81, width)
    x = cast(jnp.concatenate([query[:, None, :], card], axis=1))
    for i in range(depth):
        qkv = w[start : start + 3 * width**2].reshape(width, -1)
        pos = start + 3 * width**2
        proj = w[pos : pos + width**2].reshape(width, width)
        pos += width**2
        up = w[pos : pos + width * 64].reshape(width, 64)
        down = w[pos + width * 64 : pos + width * 128].reshape(64, width)
        start = pos + width * 128
        q, k, v = cast(norm(x) @ qkv).reshape(-1, 61, 3, width // 16, 16).transpose(2, 0, 3, 1, 4)
        if i == depth - 1:
            q = q[:, :, :1]
            x = x[:, :1]
        attn = jax.nn.softmax(q @ k.swapaxes(-1, -2) * 0.25, axis=-1)
        context = cast(cast(attn) @ v).transpose(0, 2, 1, 3).reshape(x.shape)
        mid = cast(x + cast(context @ proj))
        x = cast(mid + jax.nn.relu(cast(norm(mid) @ up)) @ down)
    return x[:, 0] @ w[-width:]


def check(path, width=64, depth=1):
    count = 682 * width + depth * width * (4 * width + 128)
    with open(path, "rb") as f:
        w = np.fromfile(f, "<f4", count)
        obs = np.fromfile(f, "<u2", 128 * 688).astype(np.uint32)
        obs = (obs << 16).view(np.float32).reshape(128, 688)
        g, out = np.fromfile(f, "<f4", 256).reshape(2, 128)
        grad = np.fromfile(f, "<f4", count)
        assert not f.read(1)
    pred, vjp = jax.vjp(lambda a: value(a, jnp.asarray(obs), width, depth), jnp.asarray(w))
    ref = np.asarray(vjp(jnp.asarray(g))[0])

    def compare(name, native, expected, limit):
        err = np.linalg.norm(native - expected) / np.linalg.norm(expected)
        print(f"{name}: rel_L2={err:.6g}")
        return err < limit

    ok = compare("values", out, np.asarray(pred), 0.02)
    offset = 0
    for name, size in [
        ("cards", 600 * width),
        ("global", 81 * width),
        *[
            (f"{i}.{name}", size)
            for i in range(depth)
            for name, size in [
                ("qkv", 3 * width**2),
                ("proj", width**2),
                ("up", width * 64),
                ("down", width * 64),
            ]
        ],
        ("head", width),
    ]:
        s = slice(offset, offset + size)
        ok &= compare(name, grad[s], ref[s], 0.06)
        offset += size
    assert offset == count and ok


if __name__ == "__main__":
    check(sys.argv[1], *map(int, sys.argv[2:]))
