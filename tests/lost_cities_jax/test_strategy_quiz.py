import numpy as np

from scripts.past.strategy_quiz import task


def test_quiz_all_wagers_bonus_and_mask():
    data = {
        "hand": np.array([[0, 1, 2, 10, 12, 23, 45, 57]]),
        "length": np.array([[0, 7, 0, 0, 0]]),
        "wagers": np.array([[0, 1, 0, 0, 0]]),
        "loc": np.zeros((1, 60), dtype=int),
        "mask": np.ones((1, 96), dtype=bool),
    }
    data["mask"][0, 48] = False
    policy = np.zeros((1, 96))
    policy[0, 60] = 0.1
    policy[0, 61] = 0.9  # not an ending action
    q = task(data, 0, {"test": policy})
    assert q["gains"][:8] == [-40, 0, -40, 0, -40, 0, -11, 0]
    assert q["gains"][8] is None
    assert q["gains"][10] == q["best"] == 40
    assert q["answers"]["test"] == [10, 0]
