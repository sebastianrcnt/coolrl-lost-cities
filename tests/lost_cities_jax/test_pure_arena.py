import numpy as np
import pytest

from scripts.pure_arena import summarize


def test_mirrored_pairs_and_expedition_weighted_metrics():
    # Pair the first two deals with the last two, not adjacent games.
    a = np.array(
        [
            [3, 9, 0, 3, 1, 2, 3, 8, 4, 2, 10, 0],
            [3, 15, 3, 4, 1, 1, 1, 2, 2, 1, 17, 0],
            [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [3, 6, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1],
        ]
    )
    row = summarize(a, np.array([8, 10, -5, 0]))
    assert row["win"] == 0.5
    assert row["win_half95"] == 0
    assert row["draws"] == 1
    assert row["margin"] == 13 / 4
    assert row["opens"] == 30 / 12
    assert row["all_five"] == 3 / 12
    assert row["negative_share"] == 8 / 30
    assert row["bonus_round"] == 2 / 12
    assert row["bonuses"] == 3 / 12
    assert row["wager_round"] == 5 / 12
    assert row["wager_cards"] == 11 / 12
    assert row["wager_expeditions"] == 7 / 12
    assert row["wager_negative_share"] == 3 / 7
    assert row["forced_rounds"] == 1


def test_no_investments_and_bad_round_totals():
    totals = np.zeros((4, 12), dtype=int)
    totals[:, 0] = 3
    gap = np.zeros(4)
    row = summarize(totals, gap)
    assert row["negative_share"] is None
    assert row["wager_negative_share"] is None
    totals[0, 0] = 2
    with pytest.raises(ValueError):
        summarize(totals, gap)


def test_direct_play_swapping_actors_and_seat_preserves_actions():
    import jax
    import jax.numpy as jnp

    from lost_cities_jax.deep_sets import VARIANTS, SetsActor
    from scripts.pure_arena import op, play

    env, seats = op.paired_bank(37, 2)
    key = jax.random.PRNGKey(42)
    a = SetsActor(jnp.zeros(VARIANTS[5].count))
    b = SetsActor(jax.random.normal(key, a.weights.shape) * 0.15)
    valid, _, margin, moves, _ = play(a, env, seats, key, "direct", record=True, other=b)
    valid2, _, opposite, swapped, _ = play(b, env, 1 - seats, key, "direct", record=True, other=a)
    assert valid and valid2
    np.testing.assert_array_equal(moves, swapped)
    np.testing.assert_array_equal(margin, -opposite)
    with pytest.raises(ValueError, match="second policy"):
        play(a, env, seats, key, "direct")
