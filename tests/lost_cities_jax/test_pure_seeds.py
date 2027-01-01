import math

import pytest

from scripts.past.pure_seed_summary import stats


def test_training_seed_intervals():
    result = stats([0, 1, 2, 3, 4])
    assert result["mean"] == 2
    assert result["sd"] == pytest.approx(math.sqrt(2.5))
    assert result["low"] == pytest.approx(0.03675684)
    assert result["high"] == pytest.approx(3.96324316)
    assert stats([1] * 5)["low"] == 1
    for invalid in ([1] * 4, [1] * 6, [1] * 4 + [math.nan]):
        with pytest.raises(ValueError):
            stats(invalid)
