import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.engine import reset_from_order
from lost_cities_jax.expert import (
    expert_action,
    expert_v2_action,
    expert_v3_action,
    expert_v4_action,
)
from lost_cities_jax.match import match_legal_action_mask
from lost_cities_jax.opponents import (
    BOTS,
    bot_action,
    break_stall,
    high_card_decision,
    opponent_actions,
    paired_bank,
    paired_estimate,
    restrict_openings,
)


def test_expert_matches_original_openings():
    env, _ = paired_bank(901, 128)
    boards = jax.tree.map(lambda a: a[:16], env)
    masks = jax.vmap(match_legal_action_mask)(boards)
    moves = opponent_actions(boards.round, masks, BOTS.index("expert"))
    # Original heuristic_expert_action from the July JAX implementation.
    np.testing.assert_array_equal(
        moves, [78, 12, 36, 54, 66, 0, 48, 6, 48, 30, 48, 72, 18, 0, 12, 60]
    )
    assert masks[jnp.arange(16), moves].all()


@pytest.mark.parametrize(
    "policy", [expert_action, expert_v2_action, expert_v3_action, expert_v4_action]
)
def test_expert_cannot_see_hidden_cards(policy):
    decks = jax.vmap(lambda k: jax.random.permutation(k, 60))(
        jax.random.split(jax.random.PRNGKey(912), 32)
    )
    other = decks.at[:, 8:].set(decks[:, 8:][:, ::-1])
    choose = jax.vmap(lambda deck: policy(reset_from_order(deck)))
    np.testing.assert_array_equal(choose(decks), choose(other))


def test_bot_placement_before_draw():
    mask = jnp.zeros(96, dtype=bool).at[jnp.array([6, 8, 12, 14, 16, 24, 25])].set(True)
    assert [int(bot_action(mask, i)) for i in range(3)] == [6, 12, 14]
    only_discard = mask.at[12:].set(False)
    assert [int(bot_action(only_discard, i)) for i in range(3)] == [6, 6, 8]
    assert bot_action(only_discard.at[8].set(False), 2) == 6


def test_deck_override_preserves_placement():
    actions = jnp.arange(96)
    np.testing.assert_array_equal(break_stall(actions, 7, 8), actions)
    deck = break_stall(actions, 8, 8)
    np.testing.assert_array_equal(deck // 6, actions // 6)
    assert np.all(deck % 6 == 0)


def test_duplicate_deals_and_legal_moves():
    env, seats = paired_bank(901, 8)
    np.testing.assert_array_equal(seats, np.repeat([0, 1], 8))
    for a in jax.tree.leaves(env):
        np.testing.assert_array_equal(a[:8], a[8:])
    masks = jax.vmap(match_legal_action_mask)(env)
    for i in range(len(BOTS)):
        a = opponent_actions(env.round, masks, i)
        assert masks[jnp.arange(16), a].all()


def test_deals_are_independent_units():
    assert paired_estimate([3, 1, -1, 1]) == [1, 0]
    assert paired_estimate([1, 3, 1, 3]) == pytest.approx([2, 1.96])
    with pytest.raises(ValueError):
        paired_estimate([1, 2])


def test_v3_scores_all_three_wagers_equally():
    # Change only which copy of the red wager was dealt.
    cards = [0, 6, 13, 19, 37, 45, 49, 59]
    decks = []
    for wager in range(3):
        hand = [wager, *cards[1:]]
        decks.append(hand + [card for card in range(60) if card not in hand])
    choices = jax.vmap(lambda d: expert_v3_action(reset_from_order(d)))(jnp.array(decks))
    np.testing.assert_array_equal(choices, jnp.repeat(choices[0], 3))


def test_high_card_decision_counts_plays_only_and_respects_legality():
    hand = jnp.array([2, 8, 9, 22, 35, 36, 48, 60])  # wager, 7, 8, 9, 10, wagers, padding
    mask = jnp.ones(96, dtype=bool)
    for slot in range(7):
        for draw in (0, 5):
            action = slot * 12 + draw
            assert high_card_decision(hand, mask, action) == (True, 2 <= slot <= 4)
            assert high_card_decision(hand, mask, action + 6) == (True, False)
    blocked = mask.at[24:60].set(False)
    assert high_card_decision(hand, blocked, 12) == (False, False)


def test_opening_rules_only_filter_new_plays():
    # Three wagers and a single 2 in color zero. Color one has numbers 6, 8, 10.
    first = [0, 1, 2, 3, 19, 21, 23, 24]
    board = reset_from_order(first + [x for x in range(60) if x not in first])
    mask = jnp.ones(96, dtype=bool).at[7].set(False)
    gated = restrict_openings(board, mask, 0).reshape(8, 2, 6)
    np.testing.assert_array_equal(gated[:, 0, 0], [False] * 4 + [True, False, False, False])
    np.testing.assert_array_equal(gated[:, 1], mask.reshape(8, 2, 6)[:, 1])
    board = board._replace(col_len=board.col_len.at[0, jnp.array([0, 3, 4])].set(1))
    limited = restrict_openings(board, mask, 3).reshape(8, 2, 6)
    assert limited[:4, 0].all() and not limited[4:, 0].any()
    assert restrict_openings(board, mask, 0).reshape(8, 2, 6)[:4, 0].all()
    np.testing.assert_array_equal(restrict_openings(board, mask, 4), mask)
