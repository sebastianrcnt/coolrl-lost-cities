import pytest

from scripts.past.gae_stability import FRESH, decide


def test_stability_requires_strict_sd_and_inclusive_win_floor():
    rows = {s: dict(opens=4.2, win=0.5, all_five=0.3, margin=1) for s in FRESH}
    ref = {s: dict(r) for s, r in rows.items()}
    assert not decide(rows, ref)["support"]
    ref[6].update(opens=1, win=0.0)
    assert decide(rows, ref)["support"]
    rows[19]["win"] = 511 / 1024
    result = decide(rows, ref)
    assert not result["support"]
    assert result["seeds_6_20"]["0.60"]["below_half"] == [19]
    with pytest.raises(ValueError):
        decide({**rows, 1: rows[6]}, ref)
