"""Start positions of docs/plans/bonus-exposure.md."""

import numpy as np
import pytest

from scripts.bonus_starts import COUNT, canonical, check, fresh, make, points, views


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
    third = np.arange(60) % 3 == 0
    expected = {"bonus": True, "control": False, "balanced": third}[kind]
    assert (flips == expected).all()
    slots = np.array([list(h).index(k) for h, k in zip(rows["hand"], data["key"][:, 0])])
    assert (answers == 12 * slots).mean() == 0.5  # always taking the target solves half
    # One discarded number is the whole difference within a pair.
    delta = data["moves"][1::2].astype(int) - data["moves"][::2]
    assert (np.count_nonzero(delta, axis=1) == 1).all() and (delta.sum(1) == -6).all()


@pytest.mark.parametrize("kind", ["bonus", "control"])
def test_combinations_are_balanced_over_the_other_wagers(kind):
    data = make(kind, 400, 8)
    rows = views(data)
    n = np.arange(800)
    (target, other), rank = (data["key"].T // 12), data["key"].T % 12 - 1
    np.testing.assert_array_equal(rows["length"][n, target][::2], COUNT[kind] - 1)
    np.testing.assert_array_equal(rows["length"][n, target][1::2], COUNT[kind])
    w, v = rows["wagers"][n, target], rows["wagers"][n, other]
    np.testing.assert_array_equal(w[::2], w[1::2])
    # Pairs in which the other card beats the plain target follow one rule in both kinds.
    beaten = rank[1] * (1 + v) > rank[0] * (1 + w)
    assert beaten.mean() == (1 if kind == "bonus" else 0.5)
    assert (np.bincount(v[beaten], minlength=4) > 0.15 * beaten.sum()).all()
    exam = beaten & (v == 0)
    assert (rank[0][exam] == 9).all() and (rank[1][exam] == 10).all() and (w[exam] == 0).all()


def test_canonical_views_ignore_colors_only():
    data = make("bonus", 20, 3)
    order = np.array([3, 0, 4, 1, 2])
    recolored = dict(orders=[], moves=[])
    for deck, moves in zip(data["orders"].astype(int), data["moves"].astype(int)):
        new = order[deck // 12] * 12 + deck % 12
        hands, at, out = [sorted(deck[:8]), sorted(deck[8:16])], 16, []
        for ply, move in enumerate(moves):
            hand = hands[ply % 2]
            card = hand.pop(move // 12)
            mapped = [order[c // 12] * 12 + c % 12 for c in [*hand, card]]
            out.append(12 * sorted(mapped).index(mapped[-1]) + move % 12)
            hands[ply % 2] = sorted([*hand, deck[at]])
            at += 1
        recolored["orders"].append(new)
        recolored["moves"].append(out)
    recolored = {k: np.array(x, np.int8) for k, x in recolored.items()}
    old, new = views(data)["obs"], views(recolored)["obs"]
    assert (old != new).any(1).all()
    assert canonical(old) == canonical(new)
    assert len(set(canonical(old))) == 40


def test_known_positions_are_replaced():
    first = views(make("bonus", 6, 4))["obs"]
    known = set(canonical(first[:3]))
    data, rows, replaced = fresh("bonus", 6, 4, known)
    assert replaced == 2 and not known & set(canonical(rows["obs"]))
    np.testing.assert_array_equal(rows["obs"][4:], first[4:])
    check("bonus", data, rows)


@pytest.mark.parametrize("kind", COUNT)
def test_natural_exposure_counts_exactly_the_bonus_flips(kind):
    import jax

    from lost_cities_jax.match_ppo import replay_last_round
    from scripts.bonus_exposure import bonus_decisions

    data = make(kind, 30, 9)
    env, _ = replay_last_round(data["orders"], data["moves"].astype(np.int32))
    eighth, last, flips = map(np.asarray, jax.vmap(bonus_decisions)(env.round))
    assert last.all()
    # Only the "on" half has seven cards down.
    third = np.arange(30) % 3 == 0
    expected = {"bonus": True, "control": False, "balanced": third}[kind]
    assert not flips[::2].any() and (flips[1::2] == expected).all()
    assert eighth[1::2].all() == (kind != "control")
