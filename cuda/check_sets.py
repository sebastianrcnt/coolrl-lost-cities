"""Verify the entire Deep Sets logit vector and gradient on CUDA game states."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.deep_sets import SHAPES, auxiliary_loss, logits
from lost_cities_jax.native import load_native


def check_relu(weights, obs, dz, grad, activations):
    """Isolate derivative discontinuities without relaxing the gradient tolerance."""
    layers = []

    def capture(x):
        layers.append(np.asarray(x))
        return jax.nn.relu(x)

    logits(weights, obs, activation=capture)
    masks = []
    crossings = 0
    for i, x in enumerate(layers):
        actual = activations[:x.size].reshape(x.shape)
        activations = activations[x.size:]
        np.testing.assert_allclose(actual, np.maximum(x, 0), rtol=1e-5, atol=3e-5)
        masks.append(actual > 0)
        crossing = masks[-1] != (x > 0)
        if crossing.any():
            crossings += int(crossing.sum())
            peak = max(abs(x[crossing]).max(), abs(actual[crossing]).max())
            print(f"ReLU layer={i} crossings={crossing.sum()} max_abs={peak:.8g}")
            if peak > 1e-5:
                raise ValueError("ReLU mismatch away from zero")
    assert not activations.size
    if not crossings:
        raise ValueError("Gradient mismatch with identical ReLU gates")
    gates = iter(masks)

    def gated(x):
        return jnp.where(next(gates), x, 0.0)

    _, pullback = jax.vjp(lambda w: logits(w, obs, activation=gated), weights)
    (aligned,) = pullback(dz)
    print(f"aligned_max_grad={np.max(abs(grad - np.asarray(aligned))):.8g}")
    np.testing.assert_allclose(grad, aligned, rtol=1e-4, atol=1e-5)


def check(path, data, mode="reference", bonus_weight=1):
    actor, _ = load_native(path)
    with data.open("rb") as f:
        obs = np.fromfile(f, jnp.bfloat16, 512 * 512).reshape(512, 512)[:, :501].astype("f")
        z, dz = np.fromfile(f, "<f4", 2 * 512 * 96).reshape(2, 512, 96)
        grad = np.fromfile(f, "<f4", actor.weights.size)
        mask = np.fromfile(f, "u1", z.size).reshape(z.shape).astype(bool)
        inspect = mode == "reference" and SHAPES[actor.weights.size].width == 256
        if inspect:
            activations = np.fromfile(f, "<f4")
        assert not f.read(1)
    expected, vjp = jax.vjp(lambda w: logits(w, jnp.asarray(obs)), actor.weights)
    (g,) = vjp(jnp.asarray(dz))
    if SHAPES[actor.weights.size].auxiliary:
        def extra(w):
            _, pred = logits(w, jnp.asarray(obs), with_aux=True)
            return auxiliary_loss(pred, jnp.asarray(obs), int(bonus_weight))

        extra_grad = np.asarray(jax.grad(extra)(actor.weights))
        # The tail is supervised only, so a large policy gradient cannot mask errors.
        tail = 18 * SHAPES[actor.weights.size].width
        ref = extra_grad[-tail:]
        err = np.abs(grad[-tail:] - ref)
        print(f"aux_max_grad_error={err.max():.8g} aux_norm={np.linalg.norm(ref):.8g}")
        np.testing.assert_allclose(grad[-tail:], ref, rtol=1e-4, atol=1e-6)
        g = g + extra_grad
    expected, g = np.asarray(expected), np.asarray(g)

    # Measure the legal distribution as well as the unmasked network outputs.
    def policy(x):
        a = np.where(mask, x.astype(np.float64), -np.inf)
        p = np.exp(a - a.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    p, q = policy(expected), policy(z)
    tv = abs(p - q).sum(axis=1) * 0.5
    rel_grad = np.linalg.norm(grad - g) / max(np.linalg.norm(g), 1e-12)
    rel_z = np.linalg.norm(z - expected) / max(np.linalg.norm(expected), 1e-12)
    print(
        f"{mode} max_logit={np.max(abs(expected - z)):.8g} max_grad={np.max(abs(g - grad)):.8g} "
        f"rel_logit={rel_z:.8g} rel_grad={rel_grad:.8g} tv={tv.mean():.8g} "
        f"tv_max={tv.max():.8g} top1_changed={(p.argmax(1) != q.argmax(1)).sum()}/{len(z)}"
    )
    if not mask.any(1).all() or not all(
        np.isfinite(a).all() for a in (grad, z, expected, g, tv, rel_grad, rel_z)
    ):
        raise ValueError("Invalid network output, gradient, or mask")
    if mode in ("bf16", "fast"):
        # Smoke bounds against FP32, not a claim of bitwise equivalence.
        if rel_z > 0.05 or rel_grad > 0.2 or tv.mean() > 0.05:
            raise ValueError("Large mixed-precision deviation from FP32")
    elif mode == "split":
        # Reordered sums can flip an occasional near-zero ReLU derivative.
        if rel_z > 1e-5 or rel_grad > 0.005 or tv.mean() > 1e-5:
            raise ValueError("Large factored decoder deviation from FP32")
    else:
        if SHAPES[actor.weights.size].concat and not np.allclose(
            z, expected, rtol=1e-5, atol=3e-5
        ):
            # Long FP32 sums can cancel in the 416-input decoder. Adjudicate
            # disagreements against FP64 without increasing the tolerance.
            with jax.enable_x64():
                oracle = np.asarray(logits(actor.weights.astype("float64"), jnp.asarray(obs, "f8")))
            disputed = ~np.isclose(z, expected, rtol=1e-5, atol=3e-5)
            print(
                f"fp32_disagreements={disputed.sum()} legal={(disputed & mask).sum()} "
                f"cuda_error={abs(z - oracle)[disputed].max():.8g} "
                f"jax_error={abs(expected - oracle)[disputed].max():.8g}"
            )
            np.testing.assert_allclose(z, oracle, rtol=1e-5, atol=3e-5)
        else:
            np.testing.assert_allclose(z, expected, rtol=1e-5, atol=3e-5)
        if inspect and not np.allclose(grad, g, rtol=1e-4, atol=1e-5):
            check_relu(actor.weights, jnp.asarray(obs), jnp.asarray(dz), grad, activations)
        else:
            np.testing.assert_allclose(grad, g, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
