import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.action_review import review_action
from lost_cities_jax.engine import legal_action_mask, reset_from_order, step
from lost_cities_jax.types import LOC_DISCARD, LOC_P0_BOARD


def position():
    # A 7 can block the visible 5. The second color has a wager and a 10 in hand.
    hand = [8, 23, 24, 25, 26, 27, 28, 29]
    state = reset_from_order(hand + [i for i in range(60) if i not in hand])
    return state._replace(
        draw_ptr=jnp.int32(59),
        card_loc=state.card_loc.at[6].set(LOC_DISCARD).at[12].set(LOC_P0_BOARD),
        pile=state.pile.at[0, 0].set(6),
        pile_len=state.pile_len.at[0].set(1),
        col_len=state.col_len.at[0, 1].set(1),
        col_hs=state.col_hs.at[0, 1].set(1),
    )


def test_last_draw_matches_engine_for_every_legal_placement():
    state = position()
    # Seven cards including two wagers, with a 6 on top.
    state = state._replace(
        card_loc=state.card_loc.at[jnp.array([0, 1, 3, 4, 5, 7, 6])].set(LOC_P0_BOARD),
        pile_len=jnp.zeros_like(state.pile_len),
        col_len=state.col_len.at[0, 0].set(7),
        col_top=state.col_top.at[0, 0].set(6),
        col_hs=state.col_hs.at[0, 0].set(2),
    )
    actions = jnp.arange(0, 96, 6)
    legal = legal_action_mask(state)[actions]
    scores = jax.vmap(lambda a: step(state, a)[1][0])(actions)
    best = scores[legal].max()
    reviews = jax.jit(jax.vmap(review_action, (None, 0)))(state, actions)
    np.testing.assert_array_equal(reviews.lost_points[legal], best - scores[legal])
    assert (reviews.corrected[legal] == 0).all()
    assert review_action(state, 12).lost_points == 21


def test_last_draw_only_and_no_tie_changes():
    state = position()
    assert review_action(state, 6).lost_points == 20
    assert review_action(state, 6).corrected == 12
    assert review_action(state._replace(draw_ptr=jnp.int32(58)), 6).corrected == 6
    assert review_action(state._replace(done=jnp.bool_(True)), 6).corrected == 6
    assert review_action(state, 7).corrected == 7  # illegal same-pile discard
    empty = reset_from_order(jnp.arange(60))._replace(draw_ptr=jnp.int32(59))
    assert review_action(empty, 18).corrected == 18
    assert review_action(empty, 0).lost_points == 40


def test_newly_blocked_pickup_is_only_a_warning():
    state = position()
    review = review_action(state, 1)
    assert review.newly_blocked and review.pile_draw
    assert review.corrected == 1 and not review.final_draw and review.lost_points == 0
    assert not review_action(state, 13).newly_blocked
    blocked_before = state._replace(col_top=state.col_top.at[0, 0].set(6))
    assert not review_action(blocked_before, 1).newly_blocked
