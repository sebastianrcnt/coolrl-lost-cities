"""Measure the marginal score assigned to a registered 2 at two lengths."""

import itertools
import sys
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.deep_sets import auxiliary_targets, logits
from scripts.strategy_fixtures import _deal, replay
from scripts.strategy_interventions import _write
from scripts.past.suit_arena import load


def main(folder, paths):
    jax.config.update("jax_default_matmul_precision", "highest")
    rng = np.random.default_rng(2026123003)
    cases = [
        case
        for template in ("bonus", "eight")
        for first, second in itertools.permutations(range(5), 2)
        for _ in range(8)
        for case in _deal(template, first, second, rng)
    ]
    labels, decks, actions, targets = map(np.asarray, zip(*cases, strict=True))
    data = replay(decks, actions)
    for key in ("hand", "mask", "discard"):
        np.testing.assert_array_equal(data[key][::2], data[key][1::2])
    index = (np.arange(len(targets)), targets // 12)
    obs = data["obs"]
    length, _, score = auxiliary_targets(obs)
    np.testing.assert_array_equal(length[index].reshape(2, -1, 2)[:, 0], [[6, 7], [7, 8]])
    rows = []
    for name, path in zip(("aux", "aux-repeat", "weighted", "weighted-repeat"), paths, strict=True):
        net = load(path, None, 500)
        _, pred = logits(net.weights, obs, with_aux=True)
        values = np.asarray(pred[..., 17])[index] * 40
        for template, increment in (("bonus", 2), ("eight", 22)):
            off, on = (labels == template + suffix for suffix in ("_off", "_on"))
            actual = np.asarray(score)[index]
            np.testing.assert_array_equal(actual[on] - actual[off], increment)
            diff = values[on] - values[off]
            rows.append(
                dict(
                    model=name,
                    pairs=len(diff),
                    before=int(length[index][off][0]),
                    actual_gain=increment,
                    predicted_gain=diff.mean(),
                    gain_mae=np.abs(diff - increment).mean(),
                    before_bias=(values[off] - actual[off]).mean(),
                    after_bias=(values[on] - actual[on]).mean(),
                )
            )
    _write(folder / "gap.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
