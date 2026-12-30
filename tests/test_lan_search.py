import struct

import pytest

from scripts.lan_search import pack_view


def view():
    return dict(
        round=1,
        steps=2,
        ptr=18,
        carry=-19,
        loc=[1] * 8 + [5, 5] + [0] * 50,
        public=[False] * 60,
        piles=[[9, 8], [], [], [], []],
    )


def test_public_view_preserves_pile_order_and_hides_deck():
    data = view()
    packet = pack_view(data)
    assert packet == pack_view(dict(data, deckOrder=list(range(60)), seed="ignored"))
    fields = struct.unpack("<185i", packet)
    assert fields[:4] == (1, 2, 18, -19)
    assert fields[125:128] == (9, 8, -1)
    data["loc"][13] = 2
    with pytest.raises(ValueError):
        pack_view(data)
    data["public"][13] = True
    assert pack_view(data) != packet


@pytest.mark.parametrize(
    "update",
    [
        {"loc": [0] * 60},
        {"piles": [[8, 8], [], [], [], []]},
        {"piles": [[], [8, 9], [], [], []]},
        {"ptr": 60},
        {"steps": 400},
        {"public": [True] * 60},
    ],
)
def test_reject_malformed_view(update):
    with pytest.raises(ValueError):
        pack_view(dict(view(), **update))
