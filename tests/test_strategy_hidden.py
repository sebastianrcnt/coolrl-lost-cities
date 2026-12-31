from itertools import permutations, product

import numpy as np
import pytest

from scripts.strategy_hidden import (
    TILTS,
    _loc,
    check_views,
    deal,
    grade,
    label,
    relation,
    replay,
)
from scripts.strategy_hidden_check import passive_values, referee, world
from scripts.strategy_hidden_exact import acceptable, judge, linked, parse, play, solve, tops


def cards(color, *ranks):
    """Rank 0 stands for the first wager card."""
    return [12 * color + (r + 1 if r else 0) for r in ranks]


def example(bury):
    """I hold 5 and 6 of color 0. They hold every other number of
    color 0 on their board and opened color 1 with a 2.

    Unseen: 1-7..1-10 and six dead cards, or with bury=True three of the high
    cards lie under a pile and three more dead cards are unseen.
    """
    mine = cards(0, 2)
    theirs = cards(0, 3, 4, 7, 8, 9, 10) + cards(1, 2)
    hand = cards(0, 5, 6) + cards(2, 2, 3, 4, 5, 6, 7)
    high, low = cards(1, 8, 9, 10), cards(4, 2, 3, 4)
    unseen = cards(1, 7) + cards(3, 0, 2, 3, 4, 5, 6)
    buried = high if bury else low
    unseen += low if bury else high
    rest = [x for x in range(60) if x not in mine + theirs + hand + unseen + buried]
    # Tops cannot score for either side.
    last = [12, cards(2, 0)[0], cards(3, 0)[0] + 1]
    rest = [x for x in rest if x not in last]
    piles = [[] for _ in range(5)]
    for x in sorted(buried) + rest + last:
        piles[x // 12].append(x)
    return _loc(mine, theirs, hand, piles, unseen)


def test_gains_and_linked_placements():
    empty = ((0, 0, 0),) * 5
    assert play(empty, 0)[0] == -40 and play(empty, 2)[0] == -40  # All three wagers.
    assert play(empty, 3)[0] == -18
    assert play(((0, 1, 1),) + empty[1:], 11)[0] == 20
    assert play(((9, 0, 7),) + empty[1:], 11)[0] == 30
    assert play(((9, 0, 7),) + empty[1:], 3) is None
    cols = ((2, 0, 1),) + empty[1:]
    best, ways = linked(cols, (6, 7, 24), (-1, -1, -1, 40, -1))
    assert best == 11 and ways == ((6, False, 3),)
    # Discarding onto the only pile makes its new top unavailable.
    assert linked(empty, (36,), (-1, -1, -1, 40, -1))[0] == -34


def test_hidden_cards_reverse_the_answer():
    full, spent = (judge(solve(example(b))) for b in (False, True))
    assert full["kind"]["A"] == "stop" and spent["kind"]["A"] == "extend"
    a, b = (solve(example(x)) for x in (False, True))
    np.testing.assert_array_equal(a.actions, b.actions)
    record = label([example(False), example(True)])
    assert record["relation"] == "switch" and record["pure"] and record["robust"].all()
    assert min(record["gap"]) > 0 and record["blind_loss"] > 0


def test_answers_never_claimed_without_proof():
    low = np.array([[3.0, 3], [1, 5], [0, 0]])
    high = np.array([[3.0, 3], [1, 5], [2, 2]])
    assert acceptable(low, high).tolist() == [True, True, False]
    assert acceptable(low, high, np.array([1.0, 3])).tolist() == [False, True, False]
    a, b = np.array([True, False]), np.array([False, True])
    assert relation(["open", "stop"], [a, b]) is None
    assert relation(["stop", "extend"], [a, b]) == "switch"
    assert relation(["stop", "stop"], [a, b]) is None
    assert 1 in TILTS


@pytest.mark.parametrize("bury", [False, True])
def test_engine_enumeration_agrees(bury):
    loc = example(bury)
    *_, piles, known, unseen = parse(loc)
    rng = np.random.default_rng(3)
    deck = rng.choice(unseen, 2, replace=False).tolist()
    theirs = tuple(sorted(set(known + unseen) - set(deck)))
    piles = tuple(tuple(rng.permutation(p[:-1]).tolist()) + p[-1:] for p in piles)
    fast = solve(loc, piles=piles, hands=[theirs])
    some = fast.actions[::5]
    ids, low, high = referee(world(loc, piles, theirs, 42, deck), some)
    idx = np.searchsorted(fast.actions, ids)
    np.testing.assert_array_equal(low, fast.low[idx, 0])
    np.testing.assert_array_equal(high, fast.high[idx, 0])


def test_unknown_pile_order_keeps_both_bounds_safe():
    rng = np.random.default_rng(4)
    for _ in range(4):
        order = rng.permutation(60).tolist()
        loc = np.full(60, 6)
        loc[order[:8]] = 0
        loc[order[18:]] = rng.choice([1, 2], 42)
        for c in range(3):  # Two or three buried cards under each of three piles.
            pile = [x for x in order[18:] if x // 12 == c][: 3 + c % 2]
            loc[pile[1:]] = 4
            loc[pile[0]] = 3
        *_, piles, _, unseen = parse(loc)
        hands = [tuple(sorted(rng.permutation(unseen)[:8].tolist())) for _ in range(3)]
        whole = solve(loc, hands=hands)
        orders = [[(*q, p[-1]) for q in permutations(p[:-1])] if p else [()] for p in piles]
        parts = [solve(loc, piles=x, hands=hands) for x in product(*orders)]
        assert len(parts) > 8
        np.testing.assert_array_equal(whole.low, np.min([x.low for x in parts], 0))
        # Their reply cannot depend on the order either, so the cap may be looser.
        assert (whole.high >= np.max([x.high for x in parts], 0)).all()


def test_cap_example_beats_every_combination_of_replies():
    from scripts.strategy_hidden_cap import check

    rows = {}
    for useful in (True, False):
        row, ids, low, high = check(useful, samples=1)
        stock, three = ids % 6 == 0, ids % 6 == 2
        a, b = (stock, ~stock) if useful else (three, ~three)
        assert low[a].min() > high[b].max()
        rows[useful] = row
    changed = rows[True]["loc"] != rows[False]["loc"]
    assert set(rows[True]["loc"][changed]) == {4, 6}
    for key in ("hand", "mask", "discard", "margin", "step"):
        np.testing.assert_array_equal(rows[True][key], rows[False][key])


def test_passive_opponent_sees_no_difference():
    values = []
    for bury in (False, True):
        loc = example(bury)
        *_, piles, _, unseen = parse(loc)
        values.append(passive_values(world(loc, piles, unseen[:8], 42))[1])
        assert tops(piles)[1] == tops(parse(example(not bury))[3])[1]
    np.testing.assert_array_equal(*values)


def test_deals_replay_and_differ_only_in_unseen_and_buried_cards():
    rng = np.random.default_rng(8)
    pairs = [p for _ in range(12) if (p := deal(0, 1, 1, rng))][:4]
    sides = [s for p in pairs for s in p]
    rows = replay([s[0] for s in sides], [s[1] for s in sides])
    locs = np.array([s[2] for s in sides])
    check_views(rows, locs)
    rows["margin"] = rows["margin"] + (np.arange(len(locs)) == 0)
    with pytest.raises(AssertionError):
        check_views(rows, locs)


def test_both_sides_must_be_right():
    good = np.zeros((4, 2, 96), bool)
    good[:, 0, 0] = good[:, 1, 1] = True
    slots = np.array(["switch", "stay_stop", "switch", "stay_extend"])  # One pair per set.
    key = dict(
        grade=np.array(["A", "A", "B", "B"]),
        slot=slots,
        good=good,
        kinds=np.array([["stop", "extend"]] * 4),
    )
    prob = np.zeros((16, 96))
    prob[:, 0] = 1
    mask = np.ones((16, 96), bool)
    result = grade(prob, key, mask)
    assert result["A_switch"]["top1_hits"] == 0 and result["A_switch"]["view_hits"] == 1
    prob[1::2, :2] = 0, 1
    result = grade(prob, key, mask)
    assert result["A_switch"]["top1_hits"] == result["B_switch"]["menu_hits"] == 1
    assert result["B_switch"]["changed_direction"] == 1
