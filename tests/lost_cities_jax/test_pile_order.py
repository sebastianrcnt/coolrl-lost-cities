import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax import opponents as op
from lost_cities_jax.match import match_reset
from lost_cities_jax.match_obs import MATCH_OBS_DIM, match_critic_observation, with_pile_order
from lost_cities_jax.match_ppo import create_match_train_state, make_match_rollout_fn
from lost_cities_jax.ppo import JaxPPOConfig
from lost_cities_jax.types import CARD_OBS_DIM


def play(steps, **network):
    cfg = JaxPPOConfig()
    cfg.ppo.batch_games, cfg.ppo.rollout_steps = 16, steps
    cfg.network.hidden_size = 16
    for name, value in network.items():
        setattr(cfg.network, name, value)
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 16))
    env, transitions, _, _ = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(2))
    return cfg, state, env, transitions


def test_only_buried_discards_change_and_the_order_can_be_read_back():
    _, _, env, _ = play(60)
    old = jax.vmap(match_critic_observation)(env, env.round.to_move.astype(jnp.int32))
    new = np.asarray(jax.vmap(with_pile_order)(old, env.round))
    old = np.asarray(old)
    changed = new != old
    assert not changed[:, CARD_OBS_DIM:].any()
    changed = changed[:, :CARD_OBS_DIM].reshape(-1, 60, 7)
    assert not np.delete(changed, 4, axis=2).any()
    deepest = 0
    for view, pile, sizes in zip(new, np.asarray(env.round.pile), np.asarray(env.round.pile_len)):
        cards = view[:CARD_OBS_DIM].reshape(60, 7)
        for color in range(5):
            depth = cards[12 * color : 12 * color + 12, 3] + cards[12 * color : 12 * color + 12, 4]
            order = 12 * color + np.argsort(-depth, kind="stable")[: sizes[color]]
            assert np.array_equal(order, pile[color, : sizes[color]][::-1])
            assert (depth > 0).sum() == sizes[color]
            deepest = max(deepest, sizes[color])
    assert deepest >= 3


@pytest.mark.parametrize("actor", ["mlp", "color"])
def test_evaluation_sees_the_same_inputs_as_training(actor):
    cfg, state, env, tr = play(40, pile_order=True, actor=actor)
    values = np.unique(np.asarray(tr.obs)[..., :CARD_OBS_DIM])
    assert np.isclose(values, 1 / 3).any()
    _, tr, _, _ = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(3))
    who = env.round.to_move.astype(jnp.int32)
    rows = who * 16 + jnp.arange(16)
    net = op.actor_weights(state.params, cfg.network)
    obs = jax.vmap(op.match_observation)(env, who)
    assert not np.array_equal(tr.obs[0, rows], obs)
    np.testing.assert_array_equal(tr.obs[0, rows], jax.vmap(with_pile_order)(obs, env.round))
    logits = op.policy_logits(net, obs, tr.legal_mask[0, rows], state=env, who=who)
    log_probs = jax.nn.log_softmax(logits)[jnp.arange(16), tr.action[0, rows]]
    np.testing.assert_allclose(log_probs, tr.log_prob[0, rows], atol=1e-5)
    assert tr.obs.shape[-1] == MATCH_OBS_DIM
