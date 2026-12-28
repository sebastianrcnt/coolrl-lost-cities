"""Replay the stock-size witnesses in formal/LostCities/FirstClock.lean."""

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.engine import current_hand_sorted, reset_from_order, step


def test_absolute_openings_at_every_noninitial_stock_size():
    order = np.arange(60)
    order[16], order[24] = 24, 16
    initial = reset_from_order(order)

    def position(stock):
        # Lean keeps physical hand slots. JAX sorts them again before each move.
        def advance(t, carry):
            state, hands = carry
            actor = t % 2
            recycle = (t > 0) & (t < 356 + stock)
            slot = jnp.where(recycle, 7 * actor, 0)
            card = hands[actor, slot]
            index = jnp.argmax(current_hand_sorted(state) == card)
            pile = (t + 2) % 3
            source = jnp.where(recycle, pile + 1, 0)
            drawn = jnp.where(
                recycle, state.pile[pile, state.pile_len[pile] - 1], state.deck_order[state.draw_ptr]
            )
            state, _, _ = step(state, 12 * index + 6 + source)
            return state, hands.at[actor, slot].set(drawn)

        hands = initial.deck_order[:16].reshape(2, 8)
        state, _ = jax.lax.fori_loop(0, 399, advance, (initial, hands))
        _, scores, ended = jax.vmap(step, in_axes=(None, 0))(state, 12 * jnp.arange(8))
        _, discard, _ = step(state, 6)
        return state.step_count, 60 - state.draw_ptr, ended, scores, discard

    sizes = jnp.arange(1, 44)
    count, left, ended, scores, discard = jax.jit(jax.vmap(position))(sizes)
    np.testing.assert_array_equal(count, 399)
    np.testing.assert_array_equal(left, sizes)
    assert ended.all()
    np.testing.assert_array_equal(discard, 0)
    np.testing.assert_array_equal(scores[:, :, 0], 0)
    assert (scores[:, :, 1] <= -10).all()
