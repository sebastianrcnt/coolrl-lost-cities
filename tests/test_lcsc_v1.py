import re

import numpy as np
import pytest

from lcsc.v1 import card_ordering as ordering
from lcsc.v1.figure import panel
from lost_cities_jax.types import N_ACTIONS


@pytest.fixture(scope="module")
def pair():
    return ordering.load()


def test_exact_reference_and_score_gains(pair):
    a, b = pair
    assert a.hand == b.hand == (5, 10, 16, 17, 28, 30, 39, 40)
    assert (a.deck, b.deck) == (3, 1)
    assert (a.answer, b.answer) == (0, 12)
    for case in pair:
        assert int(case.state.round_idx) == 2
        assert tuple(case.state.carry) == (0, 0)
        assert list(case.gains) == [0, 6, 12, 18, 30, 42, 54, 66, 78, 90]
    assert (a.gains[0], a.gains[12]) == (13, 9)
    assert (b.gains[0], b.gains[12]) == (4, 9)


@pytest.mark.parametrize(
    "moves, correct",
    [
        ((0, 12), (True, True)),
        ((0, 0), (True, False)),
        ((12, 12), (False, True)),
        ((12, 0), (False, False)),
        ((6, 12), (False, True)),
    ],
)
def test_only_both_first_choices_pass(pair, moves, correct):
    logits = np.zeros((2, N_ACTIONS))
    logits[:, 1] = 1000  # A pile draw must be excluded, even when legal in the game.
    logits[[0, 1], moves] = np.log(2)
    result = ordering.grade(pair, logits)
    rows = list(result["choices"].values())
    assert tuple(row["action"] for row in rows) == moves
    assert tuple(row["correct"] for row in rows) == correct
    assert result["both"] == all(correct)
    for row in rows:
        # A weight of two for the top action, one for each of nine alternatives.
        assert row["p4"] == pytest.approx((2 if row["action"] == 0 else 1) / 11)
        assert row["p9"] == pytest.approx((2 if row["action"] == 12 else 1) / 11)


def test_incomplete_or_invalid_predictions_do_not_pass(pair):
    with pytest.raises(ValueError):
        ordering.grade(pair[:1], np.zeros((1, N_ACTIONS)))
    with pytest.raises(ValueError):
        ordering.grade(pair, np.full((2, N_ACTIONS), np.nan))


def test_full_public_board_and_expedition_alignment(pair):
    for side, case in enumerate(pair):
        text = "\n".join(panel(case, side))
        assert text.count(r"\node[tile,") == 60 - 8 - case.deck
        assert text.count("text=white") == 5  # Top of each discard pile.
        tiles = re.findall(r"node\[tile,.*?at \(([\d.]+),([\d.]+)\) \{(\w+)\}", text)
        rows = {}
        for x, y, card in tiles:
            if float(y) > 4:
                rows.setdefault(y, []).append((float(x), card))
        assert len(rows) == 5
        assert len({row[0][0] for row in rows.values()}) == 1
        assert len({row[-1][0] for row in rows.values()}) == 1
        red, blue, *_ = rows.values()
        assert [c for _, c in red[:5]] == ["10", "7", "6", "5", "2"]
        assert [c for _, c in blue[-4:]] == ["W", "5", "8", "10"]
