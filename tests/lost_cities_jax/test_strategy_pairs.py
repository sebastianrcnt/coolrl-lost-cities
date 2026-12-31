"""Validate reachability, matching, and the forced-finish reference."""

import numpy as np

from scripts.past.strategy_pairs import CELLS, contrast, measure, positions, terminal_summary


def test_paired_deals_and_terminal_oracle():
    first, last, suit, regret = positions(42, 1)
    assert len(suit) == 5 * 2 * len(CELLS)
    hand = first["hand"]
    np.testing.assert_array_equal(hand, last["hand"])
    target = hand // 12 == suit[:, None]
    assert (target.sum(1) == 4).all()
    # Same ordered decision slots, playing seat and all four other cards.
    for values in (target, hand[~target], first["player"], last["player"]):
        assert not np.diff(values.reshape(10, len(CELLS), -1), axis=1).any()
    np.testing.assert_array_equal(first["player"], last["player"])
    rank = np.where(hand % 12 < 3, 0, hand % 12 - 1)
    cells = np.stack([(rank * target).sum(1), ((rank == 0) & target).sum(1)], axis=-1)
    np.testing.assert_array_equal(cells, np.tile(CELLS, (10, 1)))
    assert (last["deck_remaining"] == 1).all()
    assert (regret.min(1) == 0).all()
    # All discards score identically. Opening a number costs 20 - rank,
    # and opening with a wager costs 40, relative to discarding.
    play, discard = regret[:, ::2], regret[:, 1::2]
    assert not np.diff(discard, axis=1).any()
    np.testing.assert_array_equal(
        (play - discard)[target], np.where(rank == 0, 40, 20 - rank)[target]
    )
    uniform = measure(last["mask"] / 16, hand, suit, regret)
    assert (uniform["open"] == 0.25).all()
    assert (uniform["discard"] == 0.25).all()
    np.testing.assert_allclose(uniform["invest"][0], np.array(CELLS)[:, 1] / 16)
    np.testing.assert_allclose(uniform["skip_lower"][0], np.array([3, 3, 2, 3, 3, 2, 3, 3]) / 16)
    assert (uniform["points_lost"] > 0).all()


def test_conditioning_on_fixed_suit_and_seat():
    # Large differences between strata alone are not sampling uncertainty.
    d, half = contrast(np.tile(np.arange(10), 3))
    assert d == 4.5
    assert half == 0.0
    _, half = contrast(np.repeat([0.0, 2.0], 10))
    np.testing.assert_allclose(half, 1.96 / np.sqrt(10))


def test_terminal_span_compares_cells_inside_each_block():
    wrong = np.repeat([[0.05, 0.30], [0.9, 0.65]], 10, axis=0)
    stats = terminal_summary(dict(suboptimal=wrong, open=wrong, points_lost=wrong))
    np.testing.assert_allclose(stats["optimal_span"], 0.25)
    np.testing.assert_allclose(stats["span_half95"], 0.0)
