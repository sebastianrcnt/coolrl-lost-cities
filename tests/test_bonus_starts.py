"""Start positions of docs/plans/bonus-exposure.md."""

import numpy as np
import pytest

from scripts.bonus_starts import COUNT, check, make, points, views


def test_points_follow_the_printed_rules():
    # 2..8 of color 0: 35 - 20. One wager doubles. The eighth card adds 20 once.
    run = list(range(3, 10))
    assert points([run]) == 15
    assert points([[0, *run]]) == 50
    assert points([[]]) == 0


@pytest.mark.parametrize("kind", COUNT)
def test_pairs_have_the_planned_answers(kind):
    data = make(kind, 60, 7)
    rows = views(data)
    answers = check(kind, data, rows)
    flips = answers[::2] != answers[1::2]
    assert flips.all() if kind == "bonus" else not flips.any()
    slots = np.array([list(h).index(k) for h, k in zip(rows["hand"], data["key"][:, 0])])
    assert (answers == 12 * slots).mean() == 0.5  # always taking the target solves half
    # One discarded number is the whole difference within a pair.
    delta = data["moves"][1::2].astype(int) - data["moves"][::2]
    assert (np.count_nonzero(delta, axis=1) == 1).all() and (delta.sum(1) == -6).all()


@pytest.mark.parametrize("kind", COUNT)
def test_targets_sit_at_the_planned_count_and_never_repeat_the_exam(kind):
    data = make(kind, 200, 8)
    rows = views(data)
    colors = data["key"][:, 0] // 12
    ranks = data["key"][:, 0] % 12 - 1
    n = np.arange(len(colors))
    length = rows["length"][n, colors]
    np.testing.assert_array_equal(length[::2], COUNT[kind] - 1)
    np.testing.assert_array_equal(length[1::2], COUNT[kind])
    wagers = rows["wagers"][n, colors]
    np.testing.assert_array_equal(wagers[::2], wagers[1::2])
    assert not ((ranks == 9) & (wagers == 0)).any()
    assert len(set(wagers)) == 4 and len(set(ranks)) > 2


@pytest.mark.parametrize("kind", COUNT)
def test_natural_exposure_counts_exactly_the_bonus_flips(kind):
    import jax

    from lost_cities_jax.match_ppo import replay_last_round
    from scripts.bonus_exposure import bonus_decisions

    data = make(kind, 30, 9)
    env, _ = replay_last_round(data["orders"], data["moves"].astype(np.int32))
    eighth, last, flips = map(np.asarray, jax.vmap(bonus_decisions)(env.round))
    assert last.all()
    if kind == "bonus":  # only the "on" half has seven cards down
        assert not flips[::2].any() and flips[1::2].all() and eighth[1::2].all()
    else:
        assert not flips.any()
