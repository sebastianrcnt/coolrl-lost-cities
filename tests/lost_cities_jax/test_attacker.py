import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.attacker import challenge, make_rollout
from lost_cities_jax.expert import expert_v3_action, expert_v4_action
from lost_cities_jax.match import match_legal_action_mask, match_step
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.match_ppo import create_match_train_state, match_lead
from lost_cities_jax.opponents import actor_weights, paired_bank, policy_logits
from lost_cities_jax.ppo import load_config


def test_frozen_opponent_and_seat_relative_credits():
    cfg = load_config("configs/borealis.yaml")
    cfg.ppo.batch_games = 4
    cfg.ppo.rollout_steps = 4
    learner = create_match_train_state(cfg, jax.random.PRNGKey(7))
    rival = create_match_train_state(cfg, jax.random.PRNGKey(8))
    net = actor_weights(rival.params)
    initial, _ = paired_bank(901, 2)
    seats = jnp.arange(4) % 2
    mover = initial.round.to_move
    mask = jax.vmap(match_legal_action_mask)(initial)
    logits = policy_logits(net, jax.vmap(match_observation)(initial, mover), mask)
    expected = jax.random.categorical(jax.random.split(jax.random.PRNGKey(9), 4)[3], logits)
    after, _, tr, _, _ = make_rollout(cfg)(learner, net, initial, jax.random.PRNGKey(9))
    np.testing.assert_array_equal(tr.actor_mask[0], mover == seats)
    np.testing.assert_array_equal(tr.actor_mask[0], ~tr.actor_mask[1])
    np.testing.assert_array_equal(tr.action[0, mover != seats], expected[mover != seats])
    assert mask[jnp.arange(4), tr.action[0]].all()
    np.testing.assert_allclose(
        tr.reward.sum(0) * cfg.reward.terminal_scale,
        (1 - 2 * seats) * jax.vmap(match_lead)(after),
        atol=1e-5,
    )


def test_sampled_challenge_replays_and_reverses_sign_with_same_random_draws():
    cfg = load_config("configs/borealis.yaml")
    net = actor_weights(create_match_train_state(cfg, jax.random.PRNGKey(11)).params)
    env, seats = paired_bank(901, 3)
    key = jax.random.PRNGKey(19)
    x, done = challenge(net, net, env, seats, key)
    reverse, _ = challenge(net, net, env, 1 - seats, key)
    assert done
    np.testing.assert_array_equal(x, -reverse)


def test_expert_response_uses_expert_moves_only_on_opponent_turns():
    cfg = load_config("configs/borealis.yaml")
    cfg.ppo.batch_games = 4
    cfg.ppo.rollout_steps = 2
    learner = create_match_train_state(cfg, jax.random.PRNGKey(7))
    initial, _ = paired_bank(901, 2)
    # Put each deal in both seats so both roles are represented on the first turn.
    initial = jax.tree.map(lambda x: x[jnp.array([0, 2, 1, 3])], initial)
    run = make_rollout(cfg, opponent=expert_v3_action)
    _, _, tr, _, _ = run(learner, None, initial, jax.random.PRNGKey(9))
    fixed = initial.round.to_move != jnp.arange(4) % 2
    assert fixed.any() and not fixed.all()
    np.testing.assert_array_equal(tr.actor_mask[0], ~fixed)
    np.testing.assert_array_equal(tr.actor_mask[1], fixed)
    expected = jax.vmap(expert_v3_action)(initial.round)
    np.testing.assert_array_equal(tr.action[0, fixed], expected[fixed])


def test_mixed_rollout_uses_current_policy_and_v4_in_separate_lanes():
    cfg = load_config("configs/borealis.yaml")
    cfg.ppo.batch_games = 8
    cfg.ppo.rollout_steps = 2
    learner = create_match_train_state(cfg, jax.random.PRNGKey(7))
    env, _ = paired_bank(901, 4)
    key = jax.random.PRNGKey(9)
    run = make_rollout(cfg, opponent=expert_v4_action, half_self_play=True)
    _, _, tr, _, _ = run(learner, None, env, key)
    for t in range(2):
        key, _, _, rival_key = jax.random.split(key, 4)
        fixed = jax.vmap(expert_v4_action)(jax.tree.map(lambda x: x[:4], env.round))
        other = jax.tree.map(lambda x: x[4:], env)
        obs = jax.vmap(match_observation)(other, 1 - jnp.arange(4) % 2)
        logits = policy_logits(actor_weights(learner.params), obs, tr.legal_mask[t, 4:])
        sampled = jax.random.categorical(rival_key, logits)
        expected = jnp.concatenate([fixed, sampled])
        rivals = env.round.to_move != jnp.arange(8) % 2
        np.testing.assert_array_equal(tr.actor_mask[t], ~rivals)
        np.testing.assert_array_equal(tr.action[t, rivals], expected[rivals])
        env = jax.vmap(match_step)(env, tr.action[t])[0]
