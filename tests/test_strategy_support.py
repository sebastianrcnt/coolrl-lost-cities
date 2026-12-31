import jax
import numpy as np

from lost_cities_jax.match import match_legal_action_mask
from scripts.strategy_support import fixtures, position


def test_support_pairs():
    cases = list(fixtures(2))
    assert len(cases) == 320
    for i in range(0, len(cases), 2):
        (left, d, _), (right, swap, _) = cases[i : i + 2]
        assert left["alone_color"] == right["backed_color"]
        assert right["alone_color"] == left["backed_color"]
        assert np.all(np.sort(d) == np.arange(60))
        assert np.all(np.sort(swap) == np.arange(60))
        assert np.all((d != swap).sum(axis=1) == 2)
        assert (d[0, 7] % 12) - 1 == left["high"]
        assert d[0, 7] // 12 == left["backed_color"]
        assert swap[0, 7] // 12 == right["backed_color"]
    states = jax.jit(jax.vmap(position))(np.stack([d[0] for _, d, _ in cases]))
    legal = np.asarray(jax.vmap(match_legal_action_mask)(states))
    assert np.all(np.asarray(states.round.to_move) == 0)
    assert np.all(np.asarray(states.round.draw_ptr) == 18)
    for (info, _, acts), mask, loc in zip(
        cases, legal, np.asarray(states.round.card_loc), strict=True
    ):
        assert mask[acts].all()
        assert np.array_equal(np.where(loc == 3)[0], [12 * info["own"]])
        assert np.array_equal(np.where(loc == 4)[0], [12 * info["opp"] + 4])
        cards = np.where(loc == 1)[0][np.array(acts) // 12]
        assert list(cards % 12 - 1) == [info["low"], info["low"], 4]
        assert list(cards // 12) == [info["alone_color"], info["backed_color"], info["own"]]
