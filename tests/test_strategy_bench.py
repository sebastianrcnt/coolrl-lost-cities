import numpy as np
import pytest

from scripts.strategy_bench import behavior, puzzles, read, save, stock_gap, validate


def test_bonus_reversal_and_tied_discards():
    cases = dict(
        hand=np.tile([10, 23, 24, 25, 26, 36, 37, 38], (2, 1)),
        mask=np.ones((2, 96), dtype=bool),
        length=np.array([[6, 1, 0, 0, 0], [7, 1, 0, 0, 0]]),
        wagers=np.array([[0, 1, 0, 0, 0]] * 2),
        template=np.array(["bonus20_off", "bonus20_on"]),
    )
    gap = stock_gap(cases)
    assert gap[:, [0, 12, 6, 18]].tolist() == [[11, 0, 20, 20], [0, 9, 29, 29]]
    perfect = np.eye(96)[[12, 0]]
    stale = np.eye(96)[[12, 12]]
    assert puzzles(cases, stale, perfect)["bonus20"]["top1_hits"] == 1
    result = puzzles(cases, perfect, stale)["bonus20"]
    assert result["top1_hits"] == 0 and result["top1_lost_per_view"] == 4.5
    cases["length"][1, 0] = 6
    with pytest.raises(ValueError, match="strict"):
        puzzles(cases, stale, stale)


def test_prediction_integrity(tmp_path):
    mask = np.array([[True, False, True]])
    validate(np.array([[0.5, 0, 0.5]]), mask)
    for p in ([1], [0, 1, 0], [1, 0, -1], [0.5, 0, 0], [np.nan, 0, 0]):
        with pytest.raises(ValueError):
            validate(np.array([p]), mask)
    path = tmp_path / "inputs.npz"
    fingerprint = save(path, {"mask": mask})
    save(path, {"mask": ~mask})
    with pytest.raises(ValueError, match="mismatch"):
        read(path, fingerprint)


def test_opening_is_per_color_and_wager_has_zero_face_value():
    data = dict(
        game=np.array([0]),
        step=np.array([0]),
        deck_remaining=np.array([44]),
        hand=np.array([[2, 11, 15, 27, 39, 40, 51, 52]]),
        mask=np.ones((1, 96), bool),
        discard=np.full((1, 5), -1),
        round=np.array([0]),
        carry=np.array([0]),
        margin=np.array([0]),
    )
    for key in ("length", "top", "opp_top", "opp_length"):
        data[key] = np.zeros((1, 5), int)
    report = behavior(data, np.eye(96)[[0]])
    assert report["open_weak_w1"]["value"] == 1
    assert report["open_weak_w0"]["value"] == 0
    assert report["open_middle_w1"]["value"] is None
