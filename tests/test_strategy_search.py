import numpy as np
import pytest

from scripts.strategy_search import decisions, merge


def test_prefix_winners_and_ties(tmp_path):
    candidates = [7, 3, 4, 15]
    a = np.array(candidates + [-10, 0, 0, -1, 1, 2, 3, 4, -1, -2, -3, -4], dtype="<i4")
    a.tofile(tmp_path / "answers-0.bin")
    a.tofile(tmp_path / "answers-1.bin")
    ids, scores = merge(tmp_path, 2)
    mask = np.ones((2, 96), bool)
    assert decisions(ids, scores, mask).tolist() == [[7, 3, 15, 7]] * 2
    mask[1, 7] = False
    with pytest.raises(ValueError):
        decisions(ids, scores, mask)
    with pytest.raises(ValueError):
        merge(tmp_path, 3)
    (tmp_path / "answers-0.bin").unlink()
    with pytest.raises(ValueError):
        merge(tmp_path, 2)


def test_reports_distinguish_finish_and_continue():
    from scripts.strategy_search import breakdown

    cases = dict(
        game=np.arange(2),
        inverse=np.arange(5),
        template=np.array(["bonus_off", "bonus_on"]),
        hand=np.tile([10, 23, 24, 25, 26, 36, 37, 38], (2, 1)),
        length=np.array([[6, 1, 0, 0, 0], [7, 1, 0, 0, 0]]),
        wagers=np.zeros((2, 5), int),
        mask=np.ones((2, 96), bool),
    )
    natural = dict(game=np.array([0]), deck_remaining=np.array([2]))
    moves = np.repeat(np.array([[6, 7, 0, 12, 0]]).T, 4, axis=1)
    moves[1, 1:] = 12
    report = breakdown(cases, natural, moves)
    pair = report["0"]["pairs"]["bonus"]
    assert pair["free_end_both"] == 0 and pair["forced_correct_both"] == 1
    assert report["32"]["pairs"]["bonus"]["free_best_end_both"] == 1
