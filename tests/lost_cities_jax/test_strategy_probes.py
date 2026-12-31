"""Regression checks for the endgame measurements."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def script_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/past"))


def test_routing_uses_only_fit_data(tmp_path):
    from eval_cut_menu import MODES, summarize

    cells = np.array([[0, 1, 0, 2], [1, 1, 1, 1]])
    gains = np.zeros((2, len(MODES), 4))
    gains[0, 1] = [5, -1, 5, 3]
    gains[0, 2] = [-2, 4, -2, 0]
    gains[1, 3] = 1
    np.savez(tmp_path / "demo-0.npz", cells=cells, gains=gains)
    cells[0, 3] = 15
    gains[0, 2, 1] = -10
    gains[1, 2] = 100
    np.savez(tmp_path / "demo-1.npz", cells=cells, gains=gains)
    cfg = dict(targets=["demo"], fit=1, test=1)
    table = {r["mode"]: r for r in summarize(cfg, tmp_path)}
    assert table["fixed"]["estimate"] == 4
    # Cell 15 shares its low bit with 1. Full routing falls back to the global rule.
    assert table["own5"]["estimate"] == 1
    assert table["opp5"]["estimate"] == 4
    assert table["routed"]["estimate"] == 1.75


def test_ratio_keeps_deal_pairs():
    from eval_eight import ratio

    counts = np.array([[0, 2, 2, 0]])
    v, half = ratio(counts, np.array([[0, 1, 1, 0]]))
    assert v == 0.5 and half == 0


def test_hidden_hands_replay():
    from probe_denial import positions

    a, b, mine = positions()
    assert len(mine) == 120
    assert (a.round.card_loc != b.round.card_loc).any(axis=1).all()
