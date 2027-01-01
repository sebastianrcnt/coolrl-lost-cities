from itertools import combinations
import pytest
from scripts.past.six_report import aggregate, contrasts, NAMES, SEEDS, UPDATES, FIXED


def test_six_direct_counts_draws_and_pairs():
    rows = []
    for s in SEEDS:
        for u in UPDATES:
            for n in NAMES:
                for o in FIXED:
                    rows.append(
                        dict(
                            name=n,
                            opponent=o,
                            seed=s,
                            updates=u,
                            win=0.55,
                            margin=2,
                            opens=0,
                            all_five=0,
                            negative_share=None,
                            bonus_round=0,
                            wager_cards=0,
                            moves_per_round=44,
                        )
                    )
            for n, o in combinations(NAMES, 2):
                rows.append(
                    dict(
                        name=n, opponent=o, seed=s, updates=u, win=0.6, margin=s, losses=3, games=10
                    )
                )
    summary = aggregate(rows)
    assert len(summary) == 54
    direct = [r for r in summary if r["opponent"] == "league" and r["updates"] == 1000]
    assert direct[0]["margin"] == 3 and direct[-1]["margin"] == -3
    assert direct[0]["win"] == 0.6 and direct[-1]["win"] == 0.3
    assert summary[0]["negative_share"] is None
    assert summary[0]["seeds_with_opens"] == 0
    for r in rows:
        if r["opponent"] in FIXED:
            r["margin"] = r["seed"] * 10 + NAMES.index(r["name"])
    paired = list(contrasts(rows))
    assert len(paired) == 90
    assert paired[0]["margin"] == 1 and paired[0]["margin_half95"] == 0
    with pytest.raises(ValueError):
        aggregate(rows[:-1])
