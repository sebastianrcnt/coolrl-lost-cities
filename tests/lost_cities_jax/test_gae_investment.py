import json

import numpy as np
import pytest

from scripts.past.gae_investment import (
    LAMBDAS,
    METRICS,
    SEEDS,
    UPDATES,
    decision,
    interval,
    metrics,
    report,
)


def test_counts_and_intervals():
    a = np.array([[5, 1, 2, 2, 1, 2, 88, 10, 3], [3, 0, 2, 2, 1, 0, 30, 5, 3]])
    row = metrics(a, a[::-1])
    assert row["negative_share"] == 0.5
    assert row["opens"] == 8 / 6
    assert row["all_five"] == 1 / 6
    assert row["first_draw"] == 118 / 6
    assert row["win"] == 0.5
    a[:, :6] = 0
    assert metrics(a, a)["negative_share"] is None
    assert interval([None] * 5)["n"] == 0
    assert interval([1, None])["low"] is None
    assert interval(range(5))["low"] == pytest.approx(2 - 2.776445 / np.sqrt(2))
    a[0, 3] = 1
    with pytest.raises(ValueError):
        metrics(a, a)


def test_frozen_gate(tmp_path):
    rows = {}
    for seed in SEEDS:
        for u in UPDATES:
            for lam in LAMBDAS:
                for bot in ["v4", "v5", "self", *LAMBDAS]:
                    if bot != lam:
                        rows[seed, u, lam, bot] = dict.fromkeys(METRICS, 0.0) | dict(
                            opens={50: 0.5, 97: 4.9}.get(lam, 4.7), all_five=0.90
                        )
    rows[1, 250, 50, "v4"]["opens"] = 0.51
    rows[2, 3000, 97, "v4"]["all_five"] = 0.89
    rows[3, 3000, 97, "v4"]["all_five"] = 0.89
    report(tmp_path, rows)
    result = json.loads((tmp_path / "decision.json").read_text())
    assert result["proceed"] and not result["ppo3000"]["passed"]
    rows[2, 250, 50, "v4"]["opens"] = 0.51
    assert not decision(rows)["proceed"]
    rows[2, 250, 50, "v4"]["opens"] = 0.5
    rows[1, 1000, 97, "v4"]["opens"] = 1.0
    assert not decision(rows)["proceed"]  # four full seeds, paired interval crosses zero
    del rows[1, 250, 50, "v4"]
    with pytest.raises(ValueError):
        report(tmp_path, rows)
