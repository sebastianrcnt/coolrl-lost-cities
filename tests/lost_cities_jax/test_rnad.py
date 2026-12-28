import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.match import match_reset
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import actor_weights
from lost_cities_jax.ppo import load_config
from lost_cities_jax.rnad import PERIOD, References, make_iteration, nerd, rotate, signed_bonus


def test_compact_keeps_both_critics_and_movers_gradients():
    cfg = load_config()
    cfg.ppo.batch_games = 8
    cfg.ppo.rollout_steps = 8
    cfg.network.hidden_size = 32
    key, init, reset = jax.random.split(jax.random.PRNGKey(321), 3)
    state = create_match_train_state(cfg, init)
    net = actor_weights(state.params)
    env = jax.vmap(match_reset)(jax.random.split(reset, cfg.ppo.batch_games))
    carry = (state, References(net, net, net), env, key)
    full, metrics = make_iteration(cfg, repeats=1)(carry)
    fast, actual = make_iteration(cfg, repeats=1, compact=True)(carry)
    for a, b in zip(jax.tree.leaves(full), jax.tree.leaves(fast), strict=True):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=1e-4)
    for k in metrics:
        np.testing.assert_allclose(metrics[k], actual[k], atol=2e-6, rtol=1e-4)


def test_movers_bonus_is_zero_sum_across_seats():
    expected = jnp.array([[-1.0, -2.0, -3.0, -4.0]])
    mask = jnp.array([[True, False, False, True]])
    np.testing.assert_array_equal(signed_bonus(expected, mask), [[-1, 4, 1, -4]])


def test_nerd_masks_illegal_and_blocks_outward_force():
    legal = jnp.array([[True, True, False]])
    q = jnp.array([[1.0, -1.0, 100.0]])
    p = jnp.array([[0.5, 0.5, 0.0]])
    grad = jax.grad(lambda x: nerd(x, legal, p, q).sum())
    np.testing.assert_allclose(grad(jnp.array([[5.0, 5.0, 99.0]])), [[-1, 1, 0]])
    np.testing.assert_allclose(grad(jnp.array([[3.0, -3.0, 99.0]])), [[0, 0, 0]])
    np.testing.assert_allclose(grad(jnp.array([[-3.0, 3.0, 99.0]])), [[-1, 1, 0]])


def test_reference_switches_only_at_boundary():
    base = References(*[(jnp.array(x),) for x in (2.0, 1.0, 0.0)])
    new = (jnp.array(3.0),)
    before = rotate(base, new, PERIOD - 1)
    after = rotate(base, new, PERIOD)
    np.testing.assert_allclose(before.recent, base.recent)
    np.testing.assert_allclose(before.older, base.older)
    np.testing.assert_allclose(after.older, base.recent)
    np.testing.assert_allclose(after.recent, after.average)
    np.testing.assert_allclose(after.average, [2.001])
