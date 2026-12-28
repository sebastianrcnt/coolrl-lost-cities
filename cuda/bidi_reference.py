"""Check native CUDA mixed precision against an independent JAX VJP."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.bidi import Shape, logits, read_bidi


def load_bidi(path):
    net, step = read_bidi(Path(path).read_bytes(), path)
    return net.weights, step


def check(path, shape=Shape()):
    d = shape.width
    count = shape.count
    with open(path, "rb") as f:
        w = np.fromfile(f, "<f4", count)
        obs = np.fromfile(f, "<u2", 128 * 512).astype(np.uint32)
        obs = (obs << 16).view(np.float32).reshape(128, 512)
        g, out = np.fromfile(f, "<f4", 2 * 128 * 96).reshape(2, 128, 96)
        grad = np.fromfile(f, "<f4", count)
        assert not f.read(1)
    pred, vjp = jax.vjp(lambda a: logits(a, jnp.asarray(obs), True, shape), jnp.asarray(w))
    actual = np.asarray(vjp(jnp.asarray(g))[0])

    def compare(name, a, b, tol):
        x, y = a.ravel().astype(float), b.ravel().astype(float)
        if not np.any(y):
            print(name, "zero reference", np.linalg.norm(x))
            return not np.any(x)
        err = np.linalg.norm(x - y) / np.linalg.norm(y)
        cos = x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
        print(f"{name}: rel_L2={err:.6g} cos={cos:.7g}")
        return err < tol

    ok = compare("logits", out, np.asarray(pred), 0.02)
    start = 0
    for name, size in [
        ("card", 420 * d),
        ("global", 6 * d),
        *(
            (f"{i}.{key}", size)
            for i in range(shape.depth)
            for key, size in [
                ("QKV", 3 * d * d),
                ("proj", d * d),
                ("up", d * shape.ff),
                ("down", d * shape.ff),
            ]
        ),
        ("policy", d * 12),
    ]:
        end = start + size
        ok &= compare(name, grad[start:end], actual[start:end], 0.06)
        start = end
    assert start == count and ok


if __name__ == "__main__":
    check(sys.argv[1], Shape(*map(int, sys.argv[2:])))
