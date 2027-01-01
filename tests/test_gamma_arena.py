import numpy as np
import pytest

from scripts.past import gamma_arena as arena


def test_discount_grid_has_same_gpu_controls():
    grid = [
        (lam, g)
        for gpu in ("3090", "3060")
        for lam, group in arena.conditions(gpu).items()
        for g in group
    ]
    assert len(grid) == 15
    assert grid.count((60, 1000)) == 2
    assert set(grid) == {(lam, g) for lam in (60, 80) for g in (1000, 999, 995, 990, 980, 950, 900)}
    for gpu in ("3090", "3060"):
        assert all(group[0] == 1000 for group in arena.conditions(gpu).values())


@pytest.mark.parametrize("config", ["", "gamma=1", "gamma=nan", "gamma=0.995\ngamma=0.995"])
def test_reject_inconsistent_discount(tmp_path, config):
    folder = tmp_path / "80-995"
    folder.mkdir()
    (folder / "config.log").write_text(config)
    with pytest.raises(ValueError, match="Gamma mismatch"):
        arena.load_policy(tmp_path, 80, 995)


def test_evaluate_compares_matching_lambda_and_seat(tmp_path, monkeypatch):
    monkeypatch.setattr(arena, "DEALS", 2)
    monkeypatch.setattr(
        arena, "conditions", lambda gpu, **kwargs: {60: (1000, 990), 80: (1000, 995)}
    )
    monkeypatch.setattr(arena.op, "paired_bank", lambda *args: ())
    monkeypatch.setattr(arena, "load_policy", lambda root, lam, g: ((lam, g), "hash"))

    def play(actor, key, opponent, record):
        assert record
        lam, g = actor
        margins = np.array([1, -1, -3, 2]) + (lam - 60) + (1000 - g)
        totals = np.zeros((4, 12), dtype=int)
        totals[:, 0] = 3
        actions = np.zeros((180, 4), dtype=np.int8)
        actions[132 + (1000 - g) * 3 : 165] = -1
        return True, totals, margins, actions, 165

    monkeypatch.setattr(arena, "play", play)
    (tmp_path / "arena").mkdir()
    rows = list(arena.evaluate(tmp_path))
    assert [r["delta_margin"] for r in rows] == [0, 10, 0, 5] * 2
    assert [r["delta_win"] for r in rows] == [0, 0.5, 0, 0] * 2
    assert not any(r["delta_half95"] for r in rows)
    assert [r["delta_moves"] for r in rows] == [0, 10, 0, 5] * 2
    assert [r["moves_per_round"] for r in rows] == [44, 54, 44, 49] * 2


def test_above_one_grid():
    assert arena.conditions("3090", above=True) == {80: (1000, 1001, 1002, 1005, 1010)}
    assert arena.conditions("3060", above=True) == {60: (1000, 1001, 1002, 1005, 1010)}
