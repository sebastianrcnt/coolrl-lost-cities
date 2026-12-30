import pytest

from scripts.pure_review import gain, rank, score


@pytest.mark.parametrize("color", range(5))
def test_triple_wager_and_eight_card_bonus(color):
    cards = [12 * color + i for i in range(12)]
    assert list(map(rank, cards)) == [0, 0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    wagers = cards[:3]
    assert score(wagers) == -80
    col = wagers + [cards[i] for i in (3, 5, 6, 8)]
    assert gain(col, cards[7]) is None
    assert gain(col, cards[9]) == 8 * 4 + 20
    assert score(col + cards[9:]) == 120
    assert gain([], cards[2]) == -40
    assert gain([cards[3]], cards[2]) is None
