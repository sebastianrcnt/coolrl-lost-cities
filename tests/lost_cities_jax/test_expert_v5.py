import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.engine import legal_action_mask, reset_from_order, step
from lost_cities_jax.expert_v5 import _sample_board, expert_v5_action


def test_v5_ignores_hidden_order_and_hand():
    # Keep the observer's hand identical but exchange stock and private rival cards.
    a = reset_from_order(jnp.arange(60))
    b = reset_from_order(jnp.r_[jnp.arange(8), jnp.arange(59, 7, -1)])
    key = jax.random.PRNGKey(77)
    for x, y in zip(_sample_board(a, key), _sample_board(b, key), strict=True):
        np.testing.assert_array_equal(x, y)
    choose = jax.jit(expert_v5_action)
    move = choose(a)
    assert int(move) == int(choose(b))
    assert bool(legal_action_mask(a)[move])


def test_public_pickup_kept_and_no_duplicate_stock():
    board = reset_from_order(jnp.arange(60))
    board, _, _ = step(board, jnp.int32(6))  # discard card 0 and draw from deck
    board, _, _ = step(board, jnp.int32(1))  # play card 8 and take card 0
    assert bool(board.hand_public[0])
    sampled = _sample_board(board, jax.random.PRNGKey(1))
    assert int(sampled.card_loc[0]) == int(board.card_loc[0])
    assert int((sampled.card_loc == 2).sum()) == 8
    np.testing.assert_array_equal(
        np.sort(sampled.deck_order[int(board.draw_ptr) :]),
        np.flatnonzero(sampled.card_loc == 0),
    )
