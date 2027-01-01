import jax.numpy as jnp
import numpy as np
import pytest

from scripts.past.gae_hands import averages, features, opening_mass
from scripts.past.gae_pairs import fresh_decision


def test_color_opportunity_and_draw_options():
    hand = jnp.array([[0, 1, 3, 11, 15, 24, 38, 59]])
    mask = np.zeros((1, 8, 2, 6), dtype=bool)
    mask[0, [0, 1, 2, 3, 4, 5], 0, 0] = True
    mask[0, 3, 0, 4] = True
    mask[0, 0, 1, 0] = True
    keep, total, wagers = features(
        hand, jnp.asarray(mask).reshape(1, -1), jnp.array([[True, False, True, True, True]])
    )
    np.testing.assert_array_equal(keep, [[True, False, True, False, False]])
    np.testing.assert_array_equal(total, [[12, 2, 0, 0, 10]])
    np.testing.assert_array_equal(wagers, [[2, 0, 1, 1, 0]])
    p = jnp.array(mask.reshape(1, -1)) / mask.sum()
    np.testing.assert_allclose(opening_mass(hand, p), [[5 / 8, 1 / 8, 1 / 8, 0, 0]])


def test_weighted_strength_bins():
    c = np.array([4, 0, 1, 9, 11])
    s = np.array([0.2, 0, 1, 0, 2])
    assert averages(c, s, 2, 4) == (10, 0.1)
    assert averages(c, s, 1, 2) == (0, None)


def test_new_seeds_gate_separate_conditions():
    rows = {
        (s, lam): dict(opens=4.9, win=0.3, all_five=0.9, margin=1)
        for s in range(6, 21)
        for lam in (50, 97)
    }
    assert not fresh_decision(rows)["all_met"]
    rows[6, 50].update(opens=1, win=0.4)
    result = fresh_decision(rows)
    assert result["all_met"]
    assert result["seeds_6_20"][50]["win"]["sd"] == pytest.approx(0.1 / np.sqrt(15))
    rows[20, 97]["opens"] = 4.89999
    assert not fresh_decision(rows)["all_met"]
    rows[1, 50] = rows[6, 50]
    with pytest.raises(ValueError):
        fresh_decision(rows)
