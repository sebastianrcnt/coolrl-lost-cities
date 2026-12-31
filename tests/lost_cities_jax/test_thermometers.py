import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.match import match_reset
from lost_cities_jax.match_obs import (
    MATCH_CRITIC_OBS_DIM,
    MATCH_OBS_DIM,
    match_critic_observation,
    with_thermometers,
)
from lost_cities_jax.match_ppo import create_match_train_state, make_match_rollout_fn
from lost_cities_jax.ppo import JaxPPOConfig
from lost_cities_jax.types import N_CARDS


def test_columns_count_the_state_and_evaluation_matches_training():
    cfg = JaxPPOConfig()
    cfg.ppo.batch_games, cfg.ppo.rollout_steps = 16, 60
    cfg.network.hidden_size, cfg.network.thermometers = 16, True
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 16))
    rollout = make_match_rollout_fn(cfg)
    env, _, _, _ = rollout(state, env, jax.random.PRNGKey(2))
    _, tr, _, _ = rollout(state, env, jax.random.PRNGKey(3))

    who = np.asarray(env.round.to_move, np.int32)
    obs = jax.vmap(op.match_observation)(env, who)
    for dtype in (jnp.float32, jnp.bfloat16):
        extra = np.asarray(with_thermometers(obs.astype(dtype)).astype(jnp.float32))
        assert extra.shape == (16, 665)
        extra = extra[:, MATCH_OBS_DIM:]
        games, seats = np.arange(16)[:, None], np.stack([who, 1 - who], axis=1)
        top = np.asarray(env.round.col_top)[games, seats].reshape(16, 10, 1)
        wagers = np.asarray(env.round.col_hs)[games, seats].reshape(16, 10, 1)
        deck = N_CARDS - np.asarray(env.round.draw_ptr)[:, None]
        assert np.array_equal(extra[:, :90].reshape(16, 10, 9), top >= np.arange(2, 11))
        assert np.array_equal(extra[:, 90:120].reshape(16, 10, 3), wagers >= np.arange(1, 4))
        assert np.array_equal(extra[:, 120:], deck >= np.arange(1, 45))
    assert top.max() > 2 and wagers.max() > 0

    rows = who * 16 + np.arange(16)
    mask = tr.legal_mask[0, rows]
    logits = op.policy_logits(op.actor_weights(state.params, cfg.network), obs, mask)
    log_probs = jax.nn.log_softmax(logits)[jnp.arange(16), tr.action[0, rows]]
    np.testing.assert_allclose(log_probs, tr.log_prob[0, rows], atol=1e-5)


def test_critic_columns_only_widen_the_critic():
    cfg = JaxPPOConfig()
    cfg.network.hidden_size, cfg.network.critic_thermometers = 16, True
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    layers = state.params["params"]
    assert layers["Dense_0"]["kernel"].shape == (MATCH_OBS_DIM, 16)
    assert layers["Dense_4"]["kernel"].shape == (MATCH_CRITIC_OBS_DIM + 164, 16)
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 2))
    who = env.round.to_move.astype(jnp.int32)
    view = jax.vmap(match_critic_observation)(env, who)
    extra = with_thermometers(view)
    assert np.array_equal(extra[:, :MATCH_CRITIC_OBS_DIM], view)
    actor = with_thermometers(view[:, :MATCH_OBS_DIM])
    assert np.array_equal(extra[:, MATCH_CRITIC_OBS_DIM:], actor[:, MATCH_OBS_DIM:])
