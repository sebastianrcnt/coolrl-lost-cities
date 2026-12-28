import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.engine import board_score, legal_action_mask, step
from lost_cities_jax.finish import finish, review_endgame
from lost_cities_jax.match import match_reset
from lost_cities_jax.types import LOC_P0_HAND
from tests.lost_cities_jax.helpers import hs, num, state_with_columns


def test_terminal_scores_against_engine():
    # Every color type, eighth-card bonus and a near-maximum multiplier.
    cols = [
        [hs(0), hs(0, 1), hs(0, 2), *[num(0, i) for i in range(2, 6)]],
        [hs(1)],
        [],
        [num(3, 9)],
        [],
    ]
    hand = [num(0, 10), hs(1, 1), num(1, 4), num(2, 5), num(3, 3), num(3, 10), hs(4), num(4, 8)]
    b = state_with_columns(cols)
    b = b._replace(
        draw_ptr=jnp.int8(59),
        card_loc=b.card_loc.at[jnp.array(hand)].set(LOC_P0_HAND),
        deck_order=b.deck_order.at[59].set(num(2, 8)),
    )
    s = match_reset(jax.random.key(1))._replace(round=b, round_idx=jnp.int8(2))
    moves = jnp.arange(0, 96, 6)
    legal = legal_action_mask(b)[moves]
    out = jax.vmap(lambda m: finish(s, m))(moves)
    scores = jax.vmap(lambda m: board_score(step(b, m)[0])[0])(moves)
    np.testing.assert_array_equal(out.delta[legal], scores[legal] - board_score(b)[0])
    np.testing.assert_array_equal(out.gain[legal], scores[legal].max() - scores[legal])
    assert (out.action[legal] == 0).all()
    assert int(out.delta[0]) == 60


def test_finish_gate_and_pile_continuation():
    s = match_reset(jax.random.key(2))
    b = s.round._replace(draw_ptr=jnp.int8(59))
    # An initial number or wager loses points when used as the only card.
    early = finish(s._replace(round=b), jnp.int32(0))
    assert not early.ends and early.action == 0
    last = s._replace(round=b, round_idx=jnp.int8(2))
    end = finish(last, jnp.int32(0))
    assert end.ends and end.action == 6 and end.gain >= 10 and end.opening
    b = b._replace(pile_len=b.pile_len.at[0].set(1), pile=b.pile.at[0, 0].set(9))
    pile = last._replace(round=b)
    assert legal_action_mask(b)[1]
    cont = finish(pile, jnp.int32(1))
    assert not cont.ends and cont.gain == 0 and cont.action == 1
    capped = finish(pile._replace(round=b._replace(step_count=399)), jnp.int32(1))
    assert capped.ends and capped.action == 6 and capped.gain >= 10


def test_public_pickup_filter_at_two_cards():
    # Opening an 8 costs 12. A 6 on a wager supplies exactly 12.
    hand = [num(0, 8), num(1, 2), num(2, 7), num(2, 8), num(3, 4), num(3, 8), hs(4), num(4, 10)]
    b = state_with_columns([[], [hs(1)], [], [num(3, 7)], []])
    b = b._replace(
        card_loc=b.card_loc.at[jnp.array(hand)].set(LOC_P0_HAND),
        draw_ptr=jnp.int8(58),
        pile_len=b.pile_len.at[1].set(1),
        pile=b.pile.at[1, 0].set(num(1, 6)),
    )
    s = match_reset(jax.random.key(1))._replace(round=b, round_idx=jnp.int8(2))

    def check(s):
        assert legal_action_mask(s.round)[2]
        return review_endgame(s, jnp.int32(2))

    covered = check(s)
    assert not covered.signal and covered.action == 2
    assert review_endgame(s, jnp.int32(2), True).action == 5 * 12
    low = s._replace(round=b._replace(pile=b.pile.at[1, 0].set(num(1, 5))))
    assert check(low).signal and check(low).action == 5 * 12
    assert not check(low._replace(round_idx=jnp.int8(1))).signal
    assert not check(low._replace(round=low.round._replace(draw_ptr=jnp.int8(57)))).signal
    end = s._replace(round=b._replace(draw_ptr=jnp.int8(59)))
    assert check(end).action == 5 * 12
    assert review_endgame(s, jnp.int32(0)).action == 5 * 12
    assert review_endgame(s, jnp.int32(5 * 12 + 2)).action == 5 * 12 + 2
