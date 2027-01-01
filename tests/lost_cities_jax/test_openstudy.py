"""Confirm training and evaluation use the same choices and visible information."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.card_head import card_features
from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.match import match_legal_action_mask, match_step
from lost_cities_jax.match_obs import match_observation, match_critic_observation
from lost_cities_jax.match_ppo import create_match_train_state, make_match_rollout_fn
from lost_cities_jax.opponents import actor_weights, paired_bank, policy_logits
from lost_cities_jax.ppo import load_config, mask_logits
from scripts.past.opening_arena import paired, transfer_probability


def test_optional_entropy_counts_only_active_policy_moves():
    # A uniform actor has entropy log(number of legal moves) at each step.
    actor = ((jnp.zeros((501, 96)), jnp.zeros(96)),)
    initial, seats = paired_bank(513, 2)
    key = jax.random.PRNGKey(91)
    args = (actor, actor, initial, seats, key, 5, 5)
    raw = paired(*args)
    lead, stats, done, policy = paired(*args, track_entropy=True)
    assert done
    for before, after in zip(raw, (lead, stats, done), strict=True):
        np.testing.assert_array_equal(before, after)
    # Seats alternate within each of three rounds. Each turn has at least
    # eight legal discards and at most 96 actions.
    assert np.all(np.abs(2 * policy[:, 1] - stats[:, 8]) <= 3)
    mean_entropy = np.asarray(policy[:, 0] / policy[:, 1])
    assert np.all((np.log(8) - 1e-5 <= mean_entropy) & (mean_entropy <= np.log(96) + 1e-5))


def test_transfer_preserves_relative_choices_inside_both_groups():
    logits = jnp.array([[3.0, 2.0, 1.0, 1.0], [3.0, 2.0, 1.0, 1.0]])
    donor = -logits
    event = jnp.array([[True, True, False, False], [False] * 4])
    result = transfer_probability(logits, donor, event)
    np.testing.assert_array_equal(result[1], logits[1])
    np.testing.assert_array_equal(transfer_probability(logits, logits, event), logits)
    np.testing.assert_allclose(
        jax.nn.softmax(result[0])[:2].sum(), jax.nn.softmax(donor[0])[:2].sum(), atol=1e-6
    )
    for subset in (slice(0, 2), slice(2, 4)):
        np.testing.assert_allclose(
            jax.nn.softmax(result[0, subset]), jax.nn.softmax(logits[0, subset]), atol=1e-6
        )


def test_slot_alignment():
    env, _ = paired_bank(42, 16)

    @jax.jit
    def step(s, k):
        who = s.round.to_move
        x = jax.vmap(match_observation)(s, who)
        h = jax.vmap(current_hand_sorted)(s.round)
        col = h // 12
        board = s.round.col_len[jnp.arange(len(who))[:, None], who[:, None], col]
        rank = jnp.where(h % 12 < 3, 0, h % 12 - 1)
        mask = jax.vmap(match_legal_action_mask)(s)
        a = jax.random.categorical(k, mask_logits(jnp.zeros_like(mask, dtype=jnp.float32), mask))
        return jax.vmap(match_step)(s, a)[0], card_features(x), board, rank

    for k in jax.random.split(jax.random.PRNGKey(3), 60):
        env, x, board, rank = step(env, k)
        np.testing.assert_array_equal(x[:, :, 0], board > 0)
        np.testing.assert_allclose(x[:, :, 1] * 10, rank, atol=1e-6)
        np.testing.assert_array_equal(x[:, :, 2], rank == 0)
        np.testing.assert_array_equal(x[:, :, 5] * 8, board)


@pytest.mark.parametrize("head", ["opened", "context"])
@pytest.mark.parametrize("bf16", [False, True])
def test_zero_residual_and_training_eval_agree(head, bf16):
    cfg = load_config("configs/borealis.yaml")
    cfg.network.bf16 = bf16
    key = jax.random.PRNGKey(13)
    base = create_match_train_state(cfg, key)
    cfg.network.card_head = head
    s = create_match_train_state(cfg, key)
    env, _ = paired_bank(72, 4)
    # Let both sides open before testing the binary feature, which is zero initially.
    for _ in range(2):
        env = jax.vmap(match_step)(env, jnp.zeros(8, jnp.int32))[0]
    who = env.round.to_move
    obs = jax.vmap(match_observation)(env, who)
    critic = jax.vmap(match_critic_observation)(env, who)
    mask = jax.vmap(match_legal_action_mask)(env)
    expected = base.apply_fn(base.params, obs, critic)
    got = s.apply_fn(s.params, obs, critic)
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    s.params["params"]["card_head"]["placement"]["kernel"] = jax.random.normal(key, (32, 2))
    logits, _ = s.apply_fn(s.params, obs, critic)
    assert not np.allclose(logits, got[0])
    evaluated = policy_logits(actor_weights(s.params), obs, mask)
    if bf16:
        # Evaluation uses the FP32 trunk. Isolate the FP32 residual on both
        # sides so BF16 rounding in the training trunk cannot affect this check.
        base_eval = policy_logits(actor_weights(base.params), obs, mask)
        np.testing.assert_allclose(
            (evaluated - base_eval)[mask], (logits - expected[0])[mask], atol=1e-5
        )
    else:
        np.testing.assert_allclose(evaluated, mask_logits(logits, mask), atol=1e-5)


@pytest.mark.parametrize("cap", [3, 4])
def test_cap_applies_in_selfplay(cap):
    cfg = load_config("configs/borealis.yaml")
    cfg.ppo.batch_games = 8
    cfg.ppo.rollout_steps = 300
    cfg.ppo.opening_limit = cap
    state = create_match_train_state(cfg, jax.random.PRNGKey(2))
    env, _ = paired_bank(42, 4)
    _, tr, _, metrics = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(7))
    assert metrics["rounds_completed"] > 0
    assert metrics["opened_histogram"][cap] > 0
    assert not metrics["opened_histogram"][cap + 1 :].any()
    assert jnp.take_along_axis(tr.legal_mask, tr.action[..., None], axis=-1).all()
