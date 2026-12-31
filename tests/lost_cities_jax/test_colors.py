import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax import colors, opponents
from lost_cities_jax.match import match_legal_action_mask, match_reset, match_step
from lost_cities_jax.match_obs import match_critic_observation, match_observation
from lost_cities_jax.ppo import NetworkConfig, mask_logits


@pytest.fixture(scope="module")
def positions():
    """Views and masks of 64 matches after 0-40 random moves."""
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(0), 64))
    stop = jnp.arange(64) % 41

    def move(env, inputs):
        t, key = inputs
        legal = jax.vmap(match_legal_action_mask)(env)
        action = jax.random.categorical(key, jnp.where(legal, 0.0, -jnp.inf))
        after = jax.vmap(match_step)(env, action)
        after = after[0] if type(after) is tuple else after

        def keep(a, b):
            return jnp.where((t < stop).reshape((-1,) + (1,) * (a.ndim - 1)), b, a)

        return jax.tree_util.tree_map(keep, env, after), None

    env, _ = jax.lax.scan(move, env, (jnp.arange(40), jax.random.split(jax.random.PRNGKey(1), 40)))
    who = env.round.to_move.astype(jnp.int32)
    return jax.vmap(match_observation)(env, who), jax.vmap(match_legal_action_mask)(env)


@pytest.fixture(scope="module")
def weights():
    w = colors.init_weights(jax.random.PRNGKey(2))
    return {**w, "head": 10 * w["head"]}


def by_card(obs, logits):
    """[b, 8 slots, 2, 6] logits to [b, 5 colors, 12 cards, 2, 6], NaN when not held."""
    held = np.asarray(obs[:, :420]).reshape(-1, 60, 7)[:, :, 0] == 1
    out = np.full((len(obs), 60, 2, 6), np.nan, np.float32)
    out[held] = np.asarray(logits).reshape(-1, 2, 6)
    return out.reshape(-1, 5, 12, 2, 6)


def test_swapping_colors_swaps_the_moves(positions, weights):
    obs, _ = positions
    order = np.array([3, 0, 4, 1, 2])
    parts = [
        obs[:, :420].reshape(-1, 5, 84)[:, order].reshape(-1, 420),
        obs[:, 420:423],
        obs[:, 423:453].reshape(-1, 6, 5)[:, :, order].reshape(-1, 30),
        obs[:, 453:471],
        obs[:, 471:].reshape(-1, 2, 5, 3)[:, :, order].reshape(-1, 30),
    ]
    swapped = jnp.concatenate(parts, axis=1)
    before = by_card(obs, colors.logits(weights, obs))
    after = by_card(swapped, colors.logits(weights, swapped))
    expected = before[:, order][..., np.concatenate(([0], order + 1))]
    np.testing.assert_allclose(after, expected, atol=2e-5)


def test_readout_matches_a_loop_over_moves(positions, weights):
    obs, _ = positions
    shape = colors.Shape(depth=1)
    d, r = shape.width, colors.RANK
    h = np.asarray(colors.tokens(obs) @ weights["embed"]).reshape(-1, 6, d)

    def norm(v):
        return v / np.sqrt((v**2).mean(-1, keepdims=True) + 1e-5)

    block = {k: np.asarray(v) for k, v in weights["block0"].items()}
    q, k, v = np.split(norm(h) @ block["qkv"], 3, -1)
    z = np.zeros_like(h)
    for head in range(d // 32):
        part = slice(32 * head, 32 * head + 32)
        s = np.einsum("bqc,bkc->bqk", q[..., part], k[..., part]) / 32**0.5
        p = np.exp(s - s.max(-1, keepdims=True))
        z[..., part] = np.einsum("bqk,bkc->bqc", p / p.sum(-1, keepdims=True), v[..., part])
    h = h + z @ block["out"]
    h = norm(h + np.maximum(norm(h) @ block["up"], 0) @ block["down"])
    out = h @ np.asarray(weights["head"])
    actual = np.asarray(colors.logits(weights, obs, shape)).reshape(-1, 8, 2, 6)
    for b in range(0, 64, 9):
        hand = np.flatnonzero(np.asarray(obs[b, :420]).reshape(60, 7)[:, 0])
        for slot, card in enumerate(hand):
            c, rank = divmod(card, 12)
            for discard in range(2):
                row = out[b, c, (2 * rank + discard) * (2 + r) :][: 2 + r]
                for draw in range(6):
                    target = out[b, (draw + 5) % 6, colors.DRAW :][: 1 + r]
                    value = row[0] + target[0] + row[2:] @ target[1:] / r**0.5
                    value += row[1] * (draw == c + 1)
                    assert abs(value - actual[b, slot, discard, draw]) < 2e-4


def test_evaluation_uses_the_trained_policy(positions, weights):
    obs, legal = positions
    actor = opponents.actor_weights({"params": {"colors": weights}}, NetworkConfig(actor="color"))
    expected = mask_logits(colors.logits(weights, obs), legal)
    np.testing.assert_array_equal(opponents.policy_logits(actor, obs, legal), expected)


def test_bf16_stays_close_to_fp32(positions, weights):
    obs, _ = positions
    full = colors.logits(weights, obs)
    half = colors.logits(weights, obs, dtype=jnp.bfloat16)
    assert half.dtype == jnp.float32
    assert jnp.linalg.norm(half - full) < 0.02 * jnp.linalg.norm(full)


def test_packing_follows_the_kernel_order():
    w = jnp.arange(256 * 24.0).reshape(256, 24)
    packed = np.asarray(colors.pack(w)).reshape(2, 3, 64, 8, 2)
    for chunk, group, pair, output, member in ((0, 0, 0, 0, 1), (1, 2, 63, 7, 0), (0, 1, 5, 3, 1)):
        expected = w[128 * chunk + 2 * pair + member, 8 * group + output]
        assert packed[chunk, group, pair, output, member] == expected


def test_uniform_mixing_is_attention_without_scores(weights, positions):
    """Zero queries give equal attention, and the ablation ignores queries and keys."""
    obs, _ = positions
    d = colors.Shape().width
    zeroed = {**weights}
    for name in ("block0", "block1"):
        qkv = weights[name]["qkv"].at[:, jnp.arange(3 * d) // d < 2].set(0)
        zeroed[name] = {**weights[name], "qkv": qkv}
    uniform = colors.logits(weights, obs, colors.Shape(uniform=True))
    np.testing.assert_allclose(uniform, colors.logits(zeroed, obs), atol=2e-3)
    assert np.abs(uniform - colors.logits(weights, obs)).max() > 0.1


def test_wide_mlp_with_silent_extra_units_changes_nothing(weights, positions):
    obs, _ = positions
    wide = {**weights}
    for name in ("block0", "block1"):
        block = weights[name]
        up = jnp.concatenate([block["up"], block["up"]], axis=1)
        down = jnp.concatenate([block["down"], 0 * block["down"]])
        wide[name] = {**block, "up": up, "down": down}
    shape = colors.Shape(ffn=4)
    assert colors.init_weights(jax.random.PRNGKey(0), shape)["block0"]["up"].shape == (128, 512)
    logits = colors.logits(wide, obs, shape)
    np.testing.assert_allclose(logits, colors.logits(weights, obs), atol=2e-3)


@pytest.mark.parametrize("readout", ["mean", "pool"])
def test_critic_shares_weights_between_colors_and_sees_hidden_cards(monkeypatch, readout):
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(3), 16))
    obs = jax.vmap(match_critic_observation, in_axes=(0, None))(env, 0)
    order = np.array([3, 0, 4, 1, 2])
    parts = [
        obs[:, :420].reshape(-1, 5, 84)[:, order].reshape(-1, 420),
        obs[:, 420:423],
        obs[:, 423:453].reshape(-1, 6, 5)[:, :, order].reshape(-1, 30),
        obs[:, 453:471],
        obs[:, 471:501].reshape(-1, 2, 5, 3)[:, :, order].reshape(-1, 30),
        obs[:, 501:].reshape(-1, 5, 36)[:, order].reshape(-1, 180),
    ]
    w = colors.init_critic(jax.random.PRNGKey(4), readout=readout)
    value = colors.critic_value(w, obs, readout=readout)
    swapped = colors.critic_value(w, jnp.concatenate(parts, axis=1), readout=readout)
    np.testing.assert_allclose(value, swapped, atol=1e-4)
    assert value.shape == (16,)
    blind = colors.critic_value(w, obs.at[:, 501:].set(0), readout=readout)
    assert np.abs(value - blind).max() > 1e-4
    monkeypatch.setattr(colors, "CRITIC_CHUNK", 5)
    np.testing.assert_allclose(colors.critic_value(w, obs, readout=readout), value, atol=1e-6)
