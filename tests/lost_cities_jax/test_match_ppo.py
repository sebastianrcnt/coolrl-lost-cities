"""Phases 2-4: match reward, match observation, asymmetric critic, both-seat training."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from lost_cities_jax import bidi, opponents
from lost_cities_jax.match import match_reset, match_reset_from, match_score, match_step
from lost_cities_jax.match_obs import (
    MATCH_CRITIC_OBS_DIM,
    MATCH_OBS_DIM,
    match_critic_observation,
    match_observation,
    pure_observation,
)
from lost_cities_jax.match_ppo import (
    MIN_MATCH_PLIES,
    create_match_train_state,
    entropy_reward,
    gae_lambda,
    learning_rate_scale,
    load_starts,
    make_match_rollout_fn,
    make_match_train_iteration,
    match_ppo_update,
    match_reward,
    match_train,
)
from lost_cities_jax.ppo import JaxPPOConfig, compute_gae
from lost_cities_jax.types import DRAW_DECK, LOC_P0_HAND, N_ACTIONS, N_CARDS
from tests.lost_cities_jax.helpers import random_legal_action

_step = jax.jit(match_step)
_random_action = jax.jit(random_legal_action)


def _cfg(rollout_steps: int = 700, batch_games: int = 8) -> JaxPPOConfig:
    cfg = JaxPPOConfig()
    cfg.ppo.batch_games = batch_games
    cfg.ppo.rollout_steps = rollout_steps
    cfg.ppo.minibatches = 4
    cfg.ppo.epochs = 1
    cfg.network.hidden_size = 32
    cfg.network.num_layers = 1
    return cfg


# --- the asymmetric critic -------------------------------------------------


def test_the_critic_sees_the_opponents_hand_and_the_actor_does_not():
    match = match_reset(jax.random.PRNGKey(0))
    loc = np.asarray(match.round.card_loc)
    opp_hand = np.flatnonzero(loc == LOC_P0_HAND + 1)

    actor = np.asarray(match_observation(match, jnp.int32(0)))
    critic = np.asarray(match_critic_observation(match, jnp.int32(0)))

    # Card-major, three channels each, matching the base observation's layout.
    hidden = critic[MATCH_OBS_DIM:].reshape(N_CARDS, 3)
    assert np.array_equal(np.flatnonzero(hidden[:, 0]), opp_hand)

    # The actor's view is a strict prefix of it and carries none of that.
    assert np.array_equal(actor, critic[:MATCH_OBS_DIM])
    assert critic.shape == (MATCH_CRITIC_OBS_DIM,)


@pytest.mark.parametrize("viewer", [0, 1])
def test_hidden_hand_and_deck_swap_is_invisible_to_actor(viewer):
    orders = np.tile(np.arange(N_CARDS), (3, 1))
    a = match_reset_from(orders.copy(), [viewer, 0, 0])
    hidden = 8 * (1 - viewer) + 5
    orders[0, [hidden, 22]] = orders[0, [22, hidden]]
    b = match_reset_from(orders, [viewer, 0, 0])
    np.testing.assert_array_equal(pure_observation(a, viewer), pure_observation(b, viewer))
    np.testing.assert_array_equal(match_observation(a, viewer), match_observation(b, viewer))
    assert not np.array_equal(
        match_critic_observation(a, viewer), match_critic_observation(b, viewer)
    )


def test_privileged_input_cannot_move_the_policy_logits():
    cfg = _cfg()
    state = create_match_train_state(cfg, jax.random.PRNGKey(1))
    match = match_reset(jax.random.PRNGKey(2))

    obs = match_observation(match, jnp.int32(0))[None, :]
    critic_a = match_critic_observation(match, jnp.int32(0))[None, :]
    critic_b = critic_a.at[0, MATCH_OBS_DIM:].set(1.0)  # a totally different hidden state

    logits_a, value_a = state.apply_fn(state.params, obs, critic_a)
    logits_b, value_b = state.apply_fn(state.params, obs, critic_b)

    assert np.array_equal(np.asarray(logits_a), np.asarray(logits_b))
    # ...and the value head must actually be using it, or the critic is pointless.
    assert not np.allclose(np.asarray(value_a), np.asarray(value_b))


def test_pure_views_match_cuda_layout_for_rollout_bootstrap_and_arena():
    cfg = _cfg(rollout_steps=8, batch_games=2)
    cfg.network.pure_mlp = True
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 2))
    env = env._replace(carry=jnp.array([[41, 17], [-50, 120]]), round_idx=jnp.array([1, 2]))
    final, tr, last, _ = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(2))
    np.testing.assert_array_equal(tr.obs, tr.critic_obs)
    net = opponents.actor_weights(state.params, cfg.network)
    for i, seat in enumerate((0, 1)):
        who = jnp.full(2, seat)
        obs = jax.vmap(match_observation)(env, who)
        ref = bidi.minimal_features(obs, env.carry, who)
        rows = tr.obs[0, i * 2 : i * 2 + 2]
        np.testing.assert_allclose(rows[:, :MATCH_OBS_DIM], ref, atol=1e-6)
        assert not np.any(rows[:, MATCH_OBS_DIM:])
        mask = jnp.ones((2, N_ACTIONS), dtype=bool)
        logits = opponents.policy_logits(net, obs, mask, state=env, who=who)
        np.testing.assert_allclose(logits, state.apply_fn(state.params, rows, rows)[0], atol=1e-6)
        x = jax.vmap(pure_observation)(final, who)
        expected = state.apply_fn(state.params, x, x)[1]
        np.testing.assert_allclose(last[i * 2 : i * 2 + 2], expected, atol=1e-6)


def test_pure_rejects_extra_features():
    cfg = _cfg()
    cfg.network.pure_mlp = cfg.network.pile_order = True
    with pytest.raises(ValueError, match="Pure PPO"):
        create_match_train_state(cfg, jax.random.PRNGKey(0))


# --- the match reward ------------------------------------------------------


@pytest.mark.parametrize("mode", ["dense_margin", "terminal_margin", "terminal_win"])
def test_reward_is_zero_sum(mode):
    cfg = _cfg()
    cfg.reward.mode = mode
    state = create_match_train_state(cfg, jax.random.PRNGKey(3))
    env = jax.jit(jax.vmap(match_reset))(
        jax.random.split(jax.random.PRNGKey(4), cfg.ppo.batch_games)
    )

    rollout = make_match_rollout_fn(cfg)
    _, transitions, _, metrics = rollout(state, env, jax.random.PRNGKey(5))

    reward = np.asarray(transitions.reward)  # (T, 2 * batch)
    seat0, seat1 = reward[:, : cfg.ppo.batch_games], reward[:, cfg.ppo.batch_games :]
    assert np.allclose(seat0, -seat1)
    if mode != "dense_margin":
        assert (reward[~np.asarray(transitions.done)] == 0).all()
        assert np.any(reward != 0)
    if mode == "terminal_win":
        assert np.isin(reward, [-1, 0, 1]).all()
    assert float(metrics["matches_completed"]) > 0


def test_terminal_payoffs_use_final_lead_only():
    cfg = _cfg().reward
    after = jnp.array([100.0, -25.0, 0.0, 40.0])
    terminal = jnp.array([True, True, True, False])
    cfg.mode = "terminal_win"
    np.testing.assert_array_equal(match_reward(12.0, after, True, terminal, cfg), [1, -1, 0, 0])
    cfg.mode = "terminal_margin"
    np.testing.assert_array_equal(match_reward(12.0, after, True, terminal, cfg), [2, -0.5, 0, 0])


def test_the_dense_reward_telescopes_to_the_match_total():
    """The whole justification for paying every ply: at gamma=1 the sum is the total.

    That is what makes "score more across three rounds" the objective, rather than
    some shaped proxy for it.
    """
    match = match_reset(jax.random.PRNGKey(6))
    key = jax.random.PRNGKey(7)
    scale = 50.0

    paid = 0.0
    while not bool(match.done):
        key, step_key = jax.random.split(key)
        action = _random_action(match.round, match.round.to_move, step_key)
        before = np.asarray(match_score(match))
        match, _, _ = _step(match, action)
        after = np.asarray(match_score(match))
        paid += ((after[0] - after[1]) - (before[0] - before[1])) / scale

    final = np.asarray(match_score(match))
    total_lead = (final[0] - final[1]) / scale
    # Every point banked along the way, and nothing else.
    assert paid == pytest.approx(total_lead, abs=1e-4)


# --- both seats ------------------------------------------------------------


def test_exactly_one_seat_acts_per_ply_but_both_are_trained():
    cfg = _cfg()
    state = create_match_train_state(cfg, jax.random.PRNGKey(8))
    env = jax.jit(jax.vmap(match_reset))(
        jax.random.split(jax.random.PRNGKey(9), cfg.ppo.batch_games)
    )

    rollout = make_match_rollout_fn(cfg)
    _, transitions, last_value, _ = rollout(state, env, jax.random.PRNGKey(10))

    batch = cfg.ppo.batch_games
    actor = np.asarray(transitions.actor_mask)
    seat0, seat1 = actor[:, :batch], actor[:, batch:]

    # One mover per ply while the match is live.
    live = np.asarray(transitions.active)[:, :batch]
    assert np.array_equal(seat0 ^ seat1, live)

    # But the critic gets both seats: every live ply is a value target on both.
    assert np.asarray(transitions.active).sum() == 2 * live.sum()
    assert transitions.value.shape == (cfg.ppo.rollout_steps, 2 * batch)
    assert last_value.shape == (2 * batch,)


@pytest.mark.parametrize("bf16", [False, True])
def test_rollout_records_match_the_policy_that_played(bf16):
    """Values and log probabilities are filled in after play, from the stored views."""
    cfg = _cfg(rollout_steps=20, batch_games=4)
    cfg.network.bf16 = bf16
    state = create_match_train_state(cfg, jax.random.PRNGKey(20))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(21), 4))
    _, tr, _, _ = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(22))

    assert np.array_equal(tr.obs, tr.critic_obs[..., :MATCH_OBS_DIM])
    flat = jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), tr)
    logits, value = state.apply_fn(state.params, flat.obs, flat.critic_obs)
    log_probs = jax.nn.log_softmax(jnp.where(flat.legal_mask, logits, -1e9))
    chosen = log_probs[jnp.arange(flat.action.size), flat.action]
    # BF16 products may round differently when the batch size changes.
    atol = 0.05 if bf16 else 1e-5
    np.testing.assert_allclose(flat.value, value, atol=atol)
    np.testing.assert_allclose(flat.log_prob, jnp.where(flat.actor_mask, chosen, 0), atol=atol)
    assert bool(flat.legal_mask[jnp.arange(flat.action.size), flat.action].all())


def test_finished_matches_continue_with_unused_deals():
    steps, batch = 2 * MIN_MATCH_PLIES + 1, 4
    cfg = _cfg(rollout_steps=steps, batch_games=batch)
    state = create_match_train_state(cfg, jax.random.PRNGKey(23))
    # Always draw from the deck, so matches end as early as the rules allow.
    head = state.params["params"]["Dense_1"]
    head["bias"] = jnp.where(jnp.arange(N_ACTIONS) % 6 == DRAW_DECK, 100.0, 0.0)
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(24), batch))
    final, tr, _, metrics = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(25))

    ended = np.asarray(tr.done)[:, :batch]
    assert np.array_equal(np.flatnonzero(ended.all(axis=1)) + 1, [132, 264])
    assert ended.sum() == metrics["matches_completed"] == 2 * batch
    assert not np.asarray(final.done).any()
    decks = np.concatenate([np.asarray(x.deck_orders).reshape(-1, 60) for x in (env, final)])
    assert np.array_equal(np.sort(decks, axis=1), np.tile(np.arange(60), (len(decks), 1)))
    assert len(np.unique(decks, axis=0)) == len(decks)


def test_paired_update_matches_masked_full_batch_loss_and_gradient():
    cfg = _cfg(rollout_steps=5, batch_games=4)
    cfg.ppo.minibatches = 1
    init, reset, rollout, update = jax.random.split(jax.random.PRNGKey(42), 4)
    state = create_match_train_state(cfg, init)
    # Unit SGD makes the parameter delta equal to the negative gradient.
    tx = optax.sgd(1.0)
    state = state.replace(tx=tx, opt_state=tx.init(state.params))
    env = jax.vmap(match_reset)(jax.random.split(reset, cfg.ppo.batch_games))
    _, tr, _, _ = make_match_rollout_fn(cfg)(state, env, rollout)
    adv = jnp.linspace(-1, 1, tr.value.size).reshape(tr.value.shape)
    args = (state, tr, adv, tr.value + adv, update, cfg)
    reference, metrics = match_ppo_update(*args)
    paired, paired_metrics = match_ppo_update(*args, paired_seats=True)
    for key in metrics:
        np.testing.assert_allclose(paired_metrics[key], metrics[key], atol=1e-6)
    for actual, expected in zip(jax.tree.leaves(paired.params), jax.tree.leaves(reference.params)):
        np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_bf16_dense_layers_keep_master_weights_and_ppo_outputs_in_fp32():
    cfg = _cfg()
    cfg.network.bf16 = True
    state = create_match_train_state(cfg, jax.random.PRNGKey(11))
    obs = jnp.ones((4, MATCH_OBS_DIM))
    critic = jnp.ones((4, MATCH_CRITIC_OBS_DIM))
    logits, values = state.apply_fn(state.params, obs, critic)
    assert logits.dtype == values.dtype == jnp.float32
    for x in jax.tree.leaves((state.params, state.opt_state)):
        if jnp.issubdtype(x.dtype, jnp.floating):
            assert x.dtype == jnp.float32
    graph = jax.make_jaxpr(state.apply_fn)(state.params, obs, critic)
    dots = [eq for eq in graph.jaxpr.eqns if eq.primitive.name == "dot_general"]
    assert len(dots) == 2 * (cfg.network.num_layers + 1)
    assert all(x.aval.dtype == jnp.bfloat16 for dot in dots for x in dot.invars)


def test_self_play_is_balanced_and_a_train_step_stays_finite():
    cfg = _cfg(rollout_steps=700, batch_games=16)
    state = create_match_train_state(cfg, jax.random.PRNGKey(11))
    env = jax.jit(jax.vmap(match_reset))(jax.random.split(jax.random.PRNGKey(12), 16))
    train_iteration = make_match_train_iteration(cfg)

    state, env, _, metrics = train_iteration(state, env, jax.random.PRNGKey(13))

    assert bool(jnp.isfinite(metrics["loss"]))
    assert float(metrics["matches_completed"]) > 0
    # One network on both sides: neither seat should be favoured.
    assert 0.2 < float(metrics["match_win_rate"]) < 0.8


# --- the match observation -------------------------------------------------


def test_carry_reaches_the_observation_with_a_usable_scale():
    """The old score_diff divided by 780; a 50-point lead vanished into 0.06."""
    match = match_reset(jax.random.PRNGKey(14))
    behind = match._replace(carry=jnp.asarray([0, 50], dtype=jnp.int32))
    ahead = match._replace(carry=jnp.asarray([50, 0], dtype=jnp.int32))

    obs_behind = np.asarray(match_observation(behind, jnp.int32(0)))
    obs_ahead = np.asarray(match_observation(ahead, jnp.int32(0)))

    delta = np.abs(obs_ahead - obs_behind)
    # A 100-point swing has to be plainly visible, not a rounding error.
    assert delta.max() > 0.5
    assert (delta > 0.01).sum() >= 2  # the scalar and at least one bin flip


@pytest.mark.parametrize("round_idx", [0, 1, 2])
def test_the_round_index_is_observable(round_idx):
    match = match_reset(jax.random.PRNGKey(15))._replace(
        round_idx=jnp.asarray(round_idx, dtype=jnp.int32)
    )
    obs = np.asarray(match_observation(match, jnp.int32(0)))
    assert obs.shape == (MATCH_OBS_DIM,)
    assert np.isfinite(obs).all()


def test_whose_turn_it_is_is_observable():
    """The single-round obs never said; the critic had to read it off step_count."""
    match = match_reset(jax.random.PRNGKey(16))
    mover = int(match.round.to_move)

    from_mover = np.asarray(match_observation(match, jnp.int32(mover)))
    from_waiter = np.asarray(match_observation(match, jnp.int32(1 - mover)))
    assert not np.array_equal(from_mover, from_waiter)


@pytest.mark.parametrize("actor", ["bidi", "color"])
@pytest.mark.parametrize("bf16", [False, True])
def test_transformer_rollout_probabilities_match_the_update(bf16, actor):
    """The first minibatch sees unchanged weights, so its KL and policy ratio must be trivial."""
    cfg = _cfg(rollout_steps=64)
    cfg.network.actor, cfg.network.bf16 = actor, bf16
    cfg.ppo.minibatches = 1
    state = create_match_train_state(cfg, jax.random.PRNGKey(1))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(2), cfg.ppo.batch_games))
    train = make_match_train_iteration(cfg)
    new, env, rng, metrics = train(state, env, jax.random.PRNGKey(3))
    # BF16 rounds differently in rollout and update batches. FP32 shows the paths agree.
    assert abs(float(metrics["approx_kl"])) < (1e-4 if bf16 else 1e-5)
    before, after = state.params["params"], new.params["params"]
    assert "Dense_4" not in before  # only the critic keeps dense layers
    name = {"bidi": "bidi", "color": "colors"}[actor]
    pairs = zip(*map(jax.tree_util.tree_leaves, (before[name], after[name])), strict=True)
    assert all(not np.array_equal(a, b) for a, b in pairs)
    _, _, _, metrics = train(new, env, rng)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(metrics))


def test_learning_rate_decays_linearly_to_its_end():
    cfg = JaxPPOConfig()
    cfg.run.total_updates, cfg.ppo.epochs, cfg.ppo.minibatches = 10, 2, 5
    cfg.ppo.learning_rate, cfg.ppo.learning_rate_end = 3e-4, 3e-5
    scale = [float(learning_rate_scale(cfg, jnp.asarray(s))) for s in (0, 50, 100, 200)]
    np.testing.assert_allclose(scale, [1.0, 0.55, 0.1, 0.1], rtol=1e-5)


def test_cut_rounds_restart_and_bootstrap_from_the_critic():
    cfg = _cfg(rollout_steps=100, batch_games=8)
    cfg.ppo.round_cut = 20
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 8))
    env, tr, last, metrics = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(2))
    # No round ends within 20 plies, so every match is cut on each 20th ply.
    expected = np.zeros((100, 16), bool)
    expected[19::20] = True
    np.testing.assert_array_equal(tr.done, expected)
    np.testing.assert_array_equal(tr.active, ~expected)
    assert not np.asarray(tr.actor_mask)[expected].any()
    assert int(metrics["cut_matches"]) == 40 and int(metrics["matches_completed"]) == 0
    assert (np.asarray(env.round.step_count) == 0).all()
    advantages, returns = compute_gae(tr.reward, tr.value, tr.done, 1.0, 1.0, last)
    np.testing.assert_allclose(np.asarray(advantages)[expected], 0, atol=1e-6)
    rewards = np.asarray(tr.reward)[:19].sum(0)
    np.testing.assert_allclose(returns[0], rewards + np.asarray(tr.value)[19], atol=1e-5)


def test_start_games_restart_from_the_file_and_leave_the_others_alone(tmp_path):
    from scripts.bonus_starts import make

    path = tmp_path / "starts.npz"
    np.savez(path, **make("bonus", 8, 5))
    starts = load_starts(path)
    cfg = _cfg(rollout_steps=60, batch_games=8)
    cfg.ppo.round_cut = 20
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 8))
    plain = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(2))
    cfg.ppo.round_cut, cfg.ppo.starts, cfg.ppo.start_games = 60, str(path), 2
    env = jax.tree_util.tree_map(lambda x, s: x.at[6:].set(s[:2]), env, starts)
    _, tr, _, metrics = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(2))
    cfg.ppo.round_cut = 20
    fresh = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 8))
    _, mixed, _, _ = make_match_rollout_fn(cfg)(state, fresh, jax.random.PRNGKey(2))
    # Before anything restarts from the file, and in the ordinary games, nothing changes.
    np.testing.assert_array_equal(mixed.action[:20], plain[1].action[:20])
    np.testing.assert_array_equal(mixed.obs[:, :6], plain[1].obs[:, :6])

    done = np.asarray(tr.done)[:, 6:8]
    assert done.sum() > 2 and int(metrics["start_visits"]) == done[:-1].sum()
    assert 0 <= int(metrics["start_finishes"]) <= int(metrics["start_visits"])
    known = np.stack([match_observation(tree_row(starts, i), 1) for i in range(16)])
    for game in range(2):
        for ply in np.flatnonzero(done[:-1, game]) + 1:
            # Column 8 + game holds seat 1, which moves first in every start position.
            assert np.isclose(tr.obs[ply, 8 + 6 + game], known, atol=1e-6).all(1).any()
            assert tr.actor_mask[ply, 8 + 6 + game]


def tree_row(tree, i):
    return jax.tree_util.tree_map(lambda x: x[i], tree)


def test_a_start_position_pays_only_for_later_points(tmp_path):
    from scripts.bonus_starts import best_ending, make

    data = make("bonus", 4, 6)
    np.savez(tmp_path / "s.npz", **data)
    starts = load_starts(tmp_path / "s.npz")
    cfg = JaxPPOConfig()
    for i in range(8):
        env = tree_row(starts, i)
        _, score = best_ending(data["orders"][i].tolist(), data["moves"][i].tolist())
        for action, gain in score.items():
            after = _step(env, action)[0]
            assert bool(after.done)
            before, now = (float(x[0] - x[1]) for x in (match_score(env), match_score(after)))
            reward = float(match_reward(before, now, True, True, cfg.reward))
            np.testing.assert_allclose(reward, -gain / 50, atol=1e-6)


def test_gae_lambda_rises_between_its_two_updates():
    cfg = JaxPPOConfig()
    ppo = cfg.ppo
    ppo.epochs, ppo.minibatches, ppo.gae_lambda = 2, 5, 0.6
    assert gae_lambda(cfg, jnp.asarray(150)) == 0.6
    ppo.gae_lambda_end, ppo.gae_lambda_from, ppo.gae_lambda_to = 0.8, 10, 20
    values = [float(gae_lambda(cfg, jnp.asarray(s))) for s in (0, 100, 150, 200, 900)]
    np.testing.assert_allclose(values, [0.6, 0.6, 0.7, 0.8, 0.8], rtol=1e-5)


def test_color_critic_trains():
    cfg = _cfg(rollout_steps=32, batch_games=8)
    cfg.network.actor = cfg.network.critic = "color"
    cfg.ppo.epochs, cfg.ppo.minibatches = 1, 2
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    assert set(state.params["params"]) == {"colors", "critic_colors"}
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 8))
    new, _, _, metrics = make_match_train_iteration(cfg)(state, env, jax.random.PRNGKey(2))
    before, after = (x.params["params"]["critic_colors"] for x in (state, new))
    pairs = zip(*map(jax.tree_util.tree_leaves, (before, after)), strict=True)
    assert all(not np.array_equal(a, b) for a, b in pairs)
    assert np.isfinite(float(metrics["value_loss"]))


def test_continued_training_equals_uninterrupted_training(tmp_path):
    def train(name, updates, **kwargs):
        cfg = JaxPPOConfig()
        cfg.run.artifact_root, cfg.run.total_updates = str(tmp_path / name), updates
        cfg.network.hidden_size = 16
        cfg.ppo.batch_games, cfg.ppo.rollout_steps = 4, 32
        cfg.ppo.epochs, cfg.ppo.minibatches = 1, 2
        run = match_train(cfg, **kwargs)
        rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
        return run, [{k: v for k, v in r.items() if "seconds" not in k} for r in rows]

    _, whole = train("whole", 4)
    half, first = train("half", 2)
    _, rest = train("rest", 4, continue_from=half / "latest")
    assert first + rest == whole


def test_mirror_descent_terms_add_the_expected_gradient():
    cfg = _cfg(rollout_steps=5, batch_games=4)
    cfg.ppo.minibatches = cfg.ppo.epochs = 1
    cfg.ppo.kl_coef, cfg.ppo.entropy_reward = 0.3, 0.02
    init, reset, rollout, update = jax.random.split(jax.random.PRNGKey(42), 4)
    state = create_match_train_state(cfg, init)
    tx = optax.sgd(1.0)
    state = state.replace(tx=tx, opt_state=tx.init(state.params))
    env = jax.vmap(match_reset)(jax.random.split(reset, cfg.ppo.batch_games))
    _, tr, _, _ = make_match_rollout_fn(cfg)(state, env, rollout)
    # Learn from a policy other than the one that played, so that the KL has a slope.
    state = state.replace(params=jax.tree.map(lambda x: x * 1.5, state.params))
    adv = jnp.linspace(-1, 1, tr.value.size).reshape(tr.value.shape)
    got, metrics = match_ppo_update(state, tr, adv, tr.value, update, cfg, paired_seats=True)
    # The price in the loss alone gives the same step for given advantages.
    cfg.ppo.entropy_reward, cfg.ppo.entropy_price = 0.0, 0.02
    priced, _ = match_ppo_update(state, tr, adv, tr.value, update, cfg, paired_seats=True)
    for a, b in zip(*(jax.tree.leaves(x.params) for x in (got, priced)), strict=True):
        np.testing.assert_array_equal(a, b)
    cfg.ppo.kl_coef = cfg.ppo.entropy_price = 0.0
    plain, _ = match_ppo_update(state, tr, adv, tr.value, update, cfg, paired_seats=True)

    def extra(params):
        flat = tr.obs.reshape((-1, tr.obs.shape[-1]))
        critic = tr.critic_obs.reshape((-1, tr.critic_obs.shape[-1]))
        logits = state.apply_fn(params, flat, critic)[0].reshape(tr.logits.shape)
        new, old = (
            jax.nn.log_softmax(jnp.where(tr.legal_mask, x, -1e9)) for x in (logits, tr.logits)
        )
        p, mask = jnp.exp(new), tr.actor_mask
        kl = jnp.where(tr.legal_mask, p * (new - old), 0).sum(-1)
        entropy = -jnp.where(tr.legal_mask, p * new, 0).sum(-1)
        spread = jnp.std(adv, where=mask)
        return 0.3 * kl.mean(where=mask) - 0.02 / spread * entropy.mean(where=mask), kl.mean(
            where=mask
        )

    grad, kl = jax.grad(extra, has_aux=True)(state.params)
    assert kl > 1e-4
    np.testing.assert_allclose(metrics["approx_kl"], kl, rtol=1e-3)
    for a, b, g in zip(*(jax.tree.leaves(x) for x in (got.params, plain.params, grad))):
        np.testing.assert_allclose(a - b, -g, atol=2e-6)


def test_entropy_reward_is_zero_sum_and_pays_the_mover():
    cfg = _cfg(rollout_steps=40, batch_games=4)
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 4))
    _, tr, _, _ = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(2))
    bonus = entropy_reward(tr, 0.1)
    np.testing.assert_allclose(bonus[:, :4], -bonus[:, 4:])
    np.testing.assert_allclose(bonus[tr.actor_mask], 0.1 * tr.entropy[tr.actor_mask])
    assert (bonus[tr.actor_mask] > 0).any()


def test_entropy_coefficient_moves_linearly_to_its_end():
    cfg = _cfg(rollout_steps=5, batch_games=4)
    cfg.ppo.minibatches = cfg.ppo.epochs = 1
    cfg.run.total_updates = 4
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 4))
    _, tr, _, _ = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(2))
    adv = jnp.linspace(-1, 1, tr.value.size).reshape(tr.value.shape)

    def loss(step, start, end):
        cfg.ppo.entropy_coef, cfg.ppo.entropy_coef_end = start, end
        args = (state.replace(step=step), tr, adv, tr.value, jax.random.PRNGKey(3), cfg)
        return match_ppo_update(*args)[1]["loss"]

    for step, same in ((0, 0.2), (1, 0.15), (4, 0.0), (9, 0.0)):
        np.testing.assert_allclose(loss(step, 0.2, 0.0), loss(step, same, None), rtol=1e-6)
