"""An arbitrary reordering of colors must permute all 96 joint actions."""

import itertools
import struct

import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.deep_sets import PARAMETERS, SetsActor, logits
from lost_cities_jax.native import load_native
from lost_cities_jax.opponents import policy_logits


def test_color_permutations():
    rng = np.random.default_rng(91)
    x = rng.random(501, dtype=np.float32)
    locations = rng.choice([1, 2, 4, 5, 6], 60)
    locations[[0, 2, 10, 17, 22, 26, 39, 51]] = 0
    locations[[5, 12, 40, 53]] = 3
    x[:420] = np.eye(7)[locations].ravel()
    weights = jnp.asarray(rng.normal(0, 0.2, PARAMETERS), jnp.float32)
    perms = np.array(list(itertools.permutations(range(5))))
    batch = np.tile(x, (len(perms), 1))
    batch[:, :420] = x[:420].reshape(5, 84)[perms].reshape(len(perms), -1)
    batch[:, 423:453] = x[423:453].reshape(6, 5).T[perms].transpose(0, 2, 1).reshape(-1, 30)
    sides = x[471:].reshape(2, 5, 3).transpose(1, 0, 2)
    batch[:, 471:] = sides[perms].transpose(0, 2, 1, 3).reshape(-1, 30)
    z = np.asarray(logits(weights, jnp.asarray(batch))).reshape(-1, 8, 2, 6)
    hand = np.flatnonzero(locations == 0)
    for i, perm in enumerate(perms):
        slots = np.argsort(np.argsort(perm)[hand // 12], kind="stable")
        expected = z[0, slots][..., np.r_[0, 1 + perm]]
        np.testing.assert_allclose(z[i], expected, atol=2e-5)
    np.testing.assert_allclose(z[0, 0], z[0, 1])


def test_load_and_mask(tmp_path):
    path = tmp_path / "sets.bin"
    count = PARAMETERS + 682 * 512 + 2 * 513 * 512 + 513
    header = struct.pack("<8s8Ii", b"LCPPO00E", count, 512, 256, 4096, 4, 1168, 0, 3, 64000)
    path.write_bytes(header + bytes(count * 12 + 512 * 1168) + b"rng")
    actor, step = load_native(path)
    assert isinstance(actor, SetsActor) and step == 64000
    mask = jnp.arange(96) == 0
    z = policy_logits(actor, jnp.zeros(501), mask)
    assert z[0] == 0 and (z[1:] < -1e6).all()
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Incompatible"):
        load_native(path)
