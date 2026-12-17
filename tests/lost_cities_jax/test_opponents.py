import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lost_cities_jax.match import match_legal_action_mask
from lost_cities_jax.opponents import bot_action, break_stall, paired_bank, paired_estimate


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
    for i in range(3):
        a = jax.vmap(bot_action, (0, None))(masks, i)
        assert masks[jnp.arange(16), a].all()


def test_deals_are_independent_units():
    assert paired_estimate([3, 1, -1, 1]) == [1, 0]
    assert paired_estimate([1, 3, 1, 3]) == pytest.approx([2, 1.96])
    with pytest.raises(ValueError):
        paired_estimate([1, 2])
