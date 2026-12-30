"""Check FP32 CUDA card features, outputs and all gradients against Flax."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.card_head import (
    RAW_CARD_DIM,
    SplitCardActor,
    card_delta,
    card_features,
    conditional_draw_logits,
    raw_card_features,
)
from lost_cities_jax.native import load_native


def check(path, data):
    net, _ = load_native(path)
    order = (np.arange(4096) * 31 + 7) % 512
    with data.open("rb") as f:

        def read(*shape):
            return np.fromfile(f, "<f4", np.prod(shape)).reshape(shape)

        obs = jnp.asarray(read(512, 501))
        width = 16 if "slots" in net.head else net.head["shared"]["kernel"].shape[0]
        if "expedition" in net.head:
            context = read(512, 216)
            features = context[:, :128].reshape(512, 8, 16)
            np.testing.assert_allclose(
                context[:, 128:208].reshape(512, 5, 16), card_features(obs, suits=True), atol=2e-7
            )
        else:
            features = read(512, 8, width)
        logits = read(512, 96)
        train = read(4096, 96)
        dz = read(4096, 96)
        gradients = read(sum(w.size for w in jax.tree.leaves(net.head)))
        if isinstance(net, SplitCardActor):
            mask = read(512, 96).astype(bool)
            raw, rollout = read(512, 96), read(512, 96)
            draw, grad_draw = read(4096, 96), read(4096, 96)
            np.testing.assert_allclose(draw, rollout[order], atol=2e-6)
            ref, backward = jax.vjp(
                lambda x: conditional_draw_logits(x, mask[order]), jnp.asarray(raw[order])
            )
            (grad_ref,) = backward(dz * mask[order])
            np.testing.assert_allclose(draw[mask[order]], np.asarray(ref)[mask[order]], atol=3e-6)
            np.testing.assert_allclose(grad_draw, grad_ref, atol=1e-9)
            print(
                "Draw max errors:",
                np.max(abs((draw - ref) * mask[order])),
                np.max(abs(grad_draw - grad_ref)),
            )
        assert not f.read(1)

    reference = raw_card_features if width == RAW_CARD_DIM else card_features
    np.testing.assert_allclose(features, reference(obs), atol=2e-7)
    np.testing.assert_array_equal(train, logits[order])
    expected = card_delta(net.head, obs)
    np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=2e-5)
    grad = jax.grad(lambda w: jnp.sum(card_delta(w, obs[order]) * dz))(net.head)
    if "slots" in grad:
        flat = np.ravel(grad["slots"])
    else:
        flat = np.concatenate(
            [
                np.ravel(grad[layer][k])
                for layer in ("shared", "placement")
                for k in ("kernel", "bias")
            ]
        )
    for key in ("expedition", "draw"):
        if key in grad:
            flat = np.concatenate([flat, grad[key]])
    if "qkv" in grad:
        flat = np.concatenate([flat, np.ravel(grad["qkv"]), np.ravel(grad["projection"])])
    np.testing.assert_allclose(gradients, flat, rtol=1e-4, atol=2e-6)
    print(
        "Max absolute errors for logits and gradients:",
        np.max(abs(logits - expected)),
        np.max(abs(gradients - flat)),
    )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
