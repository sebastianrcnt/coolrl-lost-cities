"""Verify the entire Deep Sets logit vector and gradient on CUDA game states."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.deep_sets import PARAMETERS, logits
from lost_cities_jax.native import load_native


def check(path, data):
    actor, _ = load_native(path)
    with data.open("rb") as f:
        obs = np.fromfile(f, jnp.bfloat16, 512 * 512).reshape(512, 512)[:, :501].astype("f")
        z, dz = np.fromfile(f, "<f4", 2 * 512 * 96).reshape(2, 512, 96)
        grad = np.fromfile(f, "<f4", PARAMETERS)
        assert not f.read(1)
    expected, vjp = jax.vjp(lambda w: logits(w, jnp.asarray(obs)), actor.weights)
    (g,) = vjp(jnp.asarray(dz))
    print(
        "Max absolute logit and gradient errors", np.max(abs(expected - z)), np.max(abs(g - grad))
    )
    np.testing.assert_allclose(z, expected, rtol=1e-5, atol=3e-5)
    np.testing.assert_allclose(grad, g, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
