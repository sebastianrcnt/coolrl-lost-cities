import numpy as np
import pytest

from scripts.past.meta_arena import validate_rule


def history():
    keys = "update mean min max plus minus intercept x1 x2 x3 x4 x5".split()
    values = np.zeros(50, dtype=[(key, float) for key in keys])
    values["update"] = np.arange(10, 501, 10)
    values["intercept"] = np.log(4)
    for key in ("min", "mean", "max"):
        values[key] = 0.8
    return values


@pytest.mark.parametrize("mode", ["global", "progress", "state"])
def test_zero_signal_preserves_lambda(mode):
    h = history()
    validate_rule(mode, h)
    h["mean"][9] = 0.5
    with pytest.raises(ValueError):
        validate_rule(mode, h)


def test_progress_and_signed_adam_steps():
    h = history()
    h["plus"] = 0.30
    steps = 0.04 * np.arange(1, 51)
    h["intercept"] += steps
    h["x1"] = -steps
    z = h["intercept"] - steps * (h["update"] - 1) / 499
    for key in ("min", "mean", "max"):
        h[key] = 1 / (1 + np.exp(-z))
    validate_rule("progress", h)
    with pytest.raises(ValueError):
        validate_rule("global", h)
    h["plus"][0] = 0
    with pytest.raises(ValueError):
        validate_rule("progress", h)


def test_incomplete_or_wrong_state_history():
    h = history()
    with pytest.raises(ValueError):
        validate_rule("state", h[:-1])
    h["x4"][23] = 0.2
    with pytest.raises(ValueError):
        validate_rule("state", h)
