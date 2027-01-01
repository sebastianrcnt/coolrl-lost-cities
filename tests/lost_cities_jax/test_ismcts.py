"""Public information, search targets and deterministic training."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.ismcts import determinize, search
from lost_cities_jax.match import match_legal_action_mask, match_reset, match_reset_from
from lost_cities_jax.match_obs import pure_observation
from lost_cities_jax.match_ppo import create_match_train_state, make_match_rollout_fn
from lost_cities_jax.ppo import SearchConfig, load_config
from lost_cities_jax.types import LOC_DECK, MAX_STEPS, N_ACTIONS, N_CARDS


def _worlds(seat):
    orders = np.tile(np.arange(N_CARDS), (3, 1))
    a = match_reset_from(orders.copy(), [seat, 0, 0])
    hidden = 8 * (1 - seat) + 3
    orders[0, [hidden, 31]] = orders[0, [31, hidden]]
    orders[1:] = orders[1:, ::-1]
    return a, match_reset_from(orders, [seat, 1, 1])


@pytest.mark.parametrize("seat", [0, 1])
def test_resampling_ignores_real_hand_stock_and_future_deals(seat):
    a, b = _worlds(seat)
    known = 8 * (1 - seat)

    def reveal(env):
        return env._replace(
            round=env.round._replace(hand_public=env.round.hand_public.at[known].set(True))
        )

    key = jax.random.PRNGKey(57)
    x, y = (determinize(reveal(env), key) for env in (a, b))
    for left, right in zip(jax.tree.leaves(x), jax.tree.leaves(y), strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(pure_observation(x, seat), pure_observation(reveal(a), seat))
    stock = np.flatnonzero(x.round.card_loc == LOC_DECK)
    np.testing.assert_array_equal(np.sort(x.round.deck_order[16:]), stock)
    np.testing.assert_array_equal(np.sort(x.round.deck_order), np.arange(N_CARDS))
    other = determinize(reveal(a), jax.random.PRNGKey(58))
    assert not np.array_equal(other.round.deck_order[16:], x.round.deck_order[16:])


def test_search_uses_only_visible_information_and_backs_up_every_simulation():
    def evaluate(actor, critic):
        return jnp.arange(N_ACTIONS) * 0.01, critic[0] - actor[1]

    cfg = SearchConfig(simulations=16, max_depth=5)
    run = jax.jit(lambda e: search(e, jax.random.PRNGKey(5), evaluate, cfg, 50.0))
    a, b = _worlds(0)
    visits = run(a)
    np.testing.assert_array_equal(visits, run(b))
    assert visits.sum() == cfg.simulations
    assert not visits[~match_legal_action_mask(a)].any()


@pytest.mark.parametrize("seat", [0, 1])
def test_terminal_margin_prefers_discard_to_opening_a_losing_expedition(seat):
    env, _ = _worlds(seat)
    board = env.round._replace(step_count=jnp.int32(MAX_STEPS - 1))
    env = env._replace(round=board, round_idx=jnp.int32(2))

    def evaluate(actor, critic):
        # Equal prior on opening or discarding the first card, both drawing stock.
        # The large bootstrap would swamp the terminal score if used.
        logits = jnp.full(N_ACTIONS, -100.0).at[0].set(0.0).at[6].set(0.0)
        return logits, jnp.float32(100)

    visits = search(env, jax.random.PRNGKey(2), evaluate, SearchConfig(simulations=16), 50.0)
    assert visits[6] > visits[0] > 0


def test_rollout_samples_only_visited_actions():
    cfg = load_config("configs/ismcts.yaml")
    cfg.network.hidden_size = 16
    cfg.network.num_layers = 1
    cfg.network.bf16 = False
    cfg.ppo.batch_games = cfg.ppo.rollout_steps = 2
    cfg.ismcts.simulations = 4
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    env = jax.vmap(match_reset)(jax.random.split(jax.random.PRNGKey(1), 2))
    _, tr, _, _ = make_match_rollout_fn(cfg)(state, env, jax.random.PRNGKey(2))
    np.testing.assert_allclose(tr.search_target.sum(-1), 1)
    assert not tr.search_target[~tr.legal_mask].any()
    assert jnp.all(jnp.take_along_axis(tr.search_target, tr.action[..., None], axis=-1) > 0)
    cfg.network.pure_mlp = False
    with pytest.raises(ValueError, match="Pure MLP"):
        make_match_rollout_fn(cfg)
