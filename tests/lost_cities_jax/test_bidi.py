"""Minimal public features and token readout for the native transformer."""

import struct
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax import bidi
from lost_cities_jax.match import match_legal_action_mask, match_reset, match_step
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.native import load_native
from lost_cities_jax.opponents import policy_logits


def test_minimal_carry_uses_viewer_and_only_completed_rounds():
    x = jnp.ones((2, 501)).at[:, 454].set(-99)
    carry = jnp.array([[90, 15], [190, -10]])
    result = np.asarray(bidi.minimal_features(x, carry, jnp.array([0, 1])))
    np.testing.assert_array_equal(result[:, 454], [1, -2])
    kept = [*range(421), 422, 454, 464, 465, 466]
    np.testing.assert_array_equal(np.flatnonzero(result[0]), kept)
    assert len(kept) == 426


def test_bidi_hand_order_and_legal_mask(tmp_path):
    # With zero sublayers only the normalized residual remains. Route one
    # coordinate per held card to the corresponding action within its slot.
    n = bidi.COUNT + bidi.CRITIC
    state = np.zeros(n * 3, dtype="<f4")
    hand = np.array([0, 2, 10, 31, 32, 38, 49, 59])
    slots = np.arange(8)
    state[hand * 7 * 64 + slots] = 1
    state[bidi.COUNT - 64 * 12 + slots * 12 + slots] = 1
    path = tmp_path / "state.bin"
    header = struct.pack("<8s8Ii", b"LCPPO00D", n, 512, 256, 4096, 4, 1168, 0, 1, 128)
    path.write_bytes(header + state.tobytes() + bytes(512 * 1168 + 1))
    actor, step = load_native(path)
    assert isinstance(actor, bidi.BidiActor) and step == 128
    obs = np.zeros((1, 501), np.float32)
    obs[:, np.arange(60) * 7 + 6] = 1
    obs[:, hand * 7 + 6] = 0
    obs[:, hand * 7] = 1
    mask = jnp.ones((1, 96), bool).at[0, 1].set(False)
    with pytest.raises(ValueError, match="prior-round"):
        policy_logits(actor, jnp.asarray(obs), mask)
    z = policy_logits(
        actor,
        jnp.asarray(obs),
        mask,
        state=SimpleNamespace(carry=jnp.zeros((1, 2))),
        who=jnp.array([0]),
    )
    assert z[0, 1] < -1e6
    out = np.asarray(z).reshape(8, 12)
    np.testing.assert_array_equal(out.argmax(1), slots)
    np.testing.assert_allclose(out.max(1), 8, atol=1e-4)
    path.write_bytes(header)
    with pytest.raises(ValueError, match="Invalid transformer"):
        load_native(path)


def test_tied_encoder_matches_unrolled_forward_and_summed_gradients():
    shape = bidi.Shape(2, 2, 64, 128)
    plain = shape._replace(depth=4, repeat=1)
    w = jnp.asarray(np.random.default_rng(8).normal(0, 0.1, shape.count), jnp.float32)
    begin, end = 426 * 64, shape.count - 64 * 12
    expanded = jnp.concatenate([w[:end], w[begin:]])
    obs = jnp.zeros((1, 501)).at[0, jnp.arange(60) * 7 + (jnp.arange(60) >= 8) * 6].set(1)

    def evaluate(weights, config):
        def loss(v):
            z = bidi.logits(v, obs, shape=config)
            return jnp.square(z).sum(), z

        return jax.value_and_grad(loss, has_aux=True)(weights)

    (_, a), g = evaluate(w, shape)
    (_, b), u = evaluate(expanded, plain)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        g[begin:end], u[begin:end] + u[end : end + end - begin], rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("header", [b"LCPT", b"LCPV", b"LCPR", b"LCPF"])
def test_architecture_header(header, tmp_path):
    shape = bidi.Shape(2, 2, 128, 64, norm={b"LCPR": 1, b"LCPF": 2}.get(header, 0))
    magic = header + bytes([2, 2, 8, 4])
    n = shape.count + bidi.CRITIC
    path = tmp_path / "state.bin"
    path.write_bytes(
        struct.pack("<8s8Ii", magic, n, 512, 256, 4096, 4, 1168, 0, 1, 128)
        + bytes(12 * n + 512 * 1168 + 1)
    )
    model, _ = load_native(path)
    assert model.shape == shape and model.weights.size == shape.count
    z = jax.jit(lambda m: bidi.logits(m.weights, jnp.zeros((1, 501)), shape=m.shape))(model)
    np.testing.assert_array_equal(z, np.zeros((1, 96)))


@pytest.mark.parametrize("mode", [1, 2])
def test_pre_norm_identity_residual(mode):
    shape = bidi.Shape(depth=4, norm=mode)
    # Zero projections leave the residual unchanged until the optional final RMS.
    w = jnp.zeros(shape.count).at[: 420 * 64].set(3).at[-64 * 12 :].set(1)
    obs = jnp.zeros((1, 501)).at[0, jnp.arange(8) * 7].set(1)
    expected = 192 if mode == 1 else 192 / np.sqrt(9 + 1e-5)
    np.testing.assert_allclose(bidi.logits(w, obs, shape=shape), expected, rtol=1e-5)


@pytest.mark.parametrize("mode", [1, 2])
def test_fixed_mixing_ignores_query_key(mode):
    shape = bidi.Shape(mix=mode)
    rng = np.random.default_rng(29)
    w = jnp.asarray(rng.normal(0, 0.1, shape.count), dtype=jnp.float32)
    obs = jnp.zeros((2, 501)).at[:, jnp.arange(60) * 7 + (jnp.arange(60) >= 8) * 6].set(1)
    obs = obs.at[1, 420].set(1)
    changed = w
    for i in range(shape.depth):
        offset = 426 * 64 + i * shape.slab
        matrix = w[offset : offset + 64 * 192].reshape(64, 192).at[:, :128].set(0)
        changed = changed.at[offset : offset + 64 * 192].set(matrix.ravel())
    z = bidi.logits(w, obs, shape=shape)
    np.testing.assert_array_equal(z, bidi.logits(changed, obs, shape=shape))
    if mode == 2:
        np.testing.assert_array_equal(z[0], z[1])
    else:
        assert not np.allclose(z[0], z[1])


@pytest.mark.parametrize(
    "tag,depth,width,critic",
    [
        (b"LCPJ", 1, 64, bidi.CRITIC),
        (b"LCPK", 1, 64, bidi.VALUE_TRANSFORMER),
        (b"LCPK", 2, 64, 92800),
        (b"LCPK", 1, 128, 169216),
        (b"LCPK", 2, 128, 251136),
    ],
)
def test_independent_critic_header(tag, depth, width, critic, tmp_path):
    shape = bidi.Shape(depth=1, norm=1)
    count = shape.count + critic
    path = tmp_path / "state.bin"
    weights = np.zeros((3, count), dtype="<f4")
    weights[0, shape.count :] = 1
    payload = weights.tobytes() + bytes(512 * 1168 + 1)
    header = tag + bytes([depth, 1, width // 16, 4])
    path.write_bytes(struct.pack("<8s8Ii", header, count, 512, 256, 4096, 4, 1168, 0, 1, 128) + payload)
    model, step = load_native(path)
    assert step == 128 and model.shape == shape
    np.testing.assert_array_equal(model.weights, np.zeros(shape.count))
    wrong = b"LCPJ" if tag == b"LCPK" else b"LCPK"
    path.write_bytes(wrong + path.read_bytes()[4:])
    with pytest.raises(ValueError):
        load_native(path)


def _positions(count):
    """Real mid-match states with nonzero prior-round totals."""
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(3), count))
    step = jax.jit(jax.vmap(match_step))
    for i in range(70):
        legal = jax.vmap(match_legal_action_mask)(env)
        action = jax.random.categorical(jax.random.PRNGKey(i), jnp.where(legal, 0.0, -jnp.inf))
        env = step(env, action)[0]
    carry = jax.random.randint(jax.random.PRNGKey(9), env.carry.shape, -90, 90)
    env = env._replace(carry=carry.astype(env.carry.dtype))
    who = env.round.to_move.astype(jnp.int32)
    return env, who, jax.vmap(match_observation)(env, who)


@pytest.mark.parametrize("depth", [1, 2, 4])
@pytest.mark.parametrize("norm", [0, 1, 2])
def test_training_forward_matches_the_native_reader(depth, norm):
    shape = bidi.Shape(depth=depth, norm=norm)
    w = bidi.init_weights(jax.random.PRNGKey(depth), shape)
    assert w.shape == (shape.count,)
    env, who, obs = _positions(16)
    x = bidi.inputs(obs, env.carry, who)
    assert x.shape == (16, bidi.INPUT_DIM)
    full = bidi.minimal_features(obs, env.carry, who)
    target = jax.random.normal(jax.random.PRNGKey(5), (16, 96))

    def fast(w):
        return (bidi.train_logits(w, x, shape) * target).sum()

    def slow(w):
        return (bidi.logits(w, full, shape=shape) * target).sum()

    a, b = bidi.train_logits(w, x, shape), bidi.logits(w, full, shape=shape)
    np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-5)
    ga, gb = jax.grad(fast)(w), jax.grad(slow)(w)
    np.testing.assert_allclose(ga, gb, atol=2e-4 * float(jnp.abs(gb).max()))
    assert float(jnp.abs(gb).max()) > 0
    mixed = bidi.logits(w, full, mixed=True, shape=shape)
    rounded = bidi.train_logits(w, x, shape, jnp.bfloat16)
    assert rounded.dtype == jnp.float32
    np.testing.assert_allclose(rounded, mixed, atol=0.1 * float(jnp.abs(mixed).max()))
