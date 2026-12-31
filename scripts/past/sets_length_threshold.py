"""Compare the same 9 at lengths five, six, and seven on legal trajectories."""

import itertools
import sys
from pathlib import Path

import jax
import numpy as np

from scripts.sets_strategy import probabilities
from scripts.strategy_fixtures import _deal, replay
from scripts.strategy_interventions import _write
from scripts.past.suit_arena import load


def main(folder, paths, update=500):
    jax.config.update("jax_default_matmul_precision", "highest")
    rng = np.random.default_rng(2026123004)
    cases = []
    for name in ("bonus", "bonus20", "bonus27"):
        for a, b in itertools.permutations(range(5), 2):
            for _ in range(8):
                six, seven = _deal(name, a, b, rng)
                # Previously discard both 2 and 3, just 2, or neither.
                five = six[2].copy()
                five[3] += 6
                for actions in (five, six[2], seven[2]):
                    cases.append((six[1], actions, six[3]))
    decks, actions, target = map(np.asarray, zip(*cases, strict=True))
    data = replay(decks, actions)
    for key in ("hand", "mask", "discard"):
        np.testing.assert_array_equal(data[key], np.repeat(data[key][::3], 3, axis=0))
    idx = np.arange(len(target))
    np.testing.assert_array_equal(data["length"][idx, target // 12], np.tile([5, 6, 7], 480))
    slot = (data["hand"] == target[:, None]).argmax(1)
    np.testing.assert_array_equal(data["hand"][idx, slot], target)
    rows = []
    for name, path in zip(("F", "length", "repeat"), paths, strict=True):
        p = probabilities(load(path, None, update), data, True)
        for alt, prob in zip((10, 20, 27), p[idx, slot * 12].reshape(3, 160, 3), strict=True):
            five, six, seven = prob.mean(0)
            rows.append(
                dict(
                    model=name,
                    alternative=alt,
                    triples=len(prob),
                    p5=five,
                    p6=six,
                    p7=seven,
                    shift_without_bonus=six - five,
                    shift_with_bonus=seven - six,
                )
            )
    _write(folder / "threshold.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(Path, sys.argv[2:5])), *map(int, sys.argv[5:]))
