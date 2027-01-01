"""Test length features, including a policy-only ablation on the same deals."""
import hashlib
import sys
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.deep_sets import VARIANTS, SetsActor
from scripts.sets_strategy import probabilities
from scripts.strategy_fixtures import bank, score
from scripts.strategy_interventions import _write
from scripts.past.suit_arena import load


def main(folder, baseline, trained, step):
    jax.config.update("jax_default_matmul_precision", "highest")
    data = bank(bonus_controls=True)
    rows = []
    for name, path, variant in [("F", baseline, 5), ("length", trained, 8), ("masked", trained, 8)]:
        net = load(path, None, step)
        assert net.weights.size == VARIANTS[variant].count
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name == "masked":
            start = (88 + 416) * 64
            weights = np.asarray(net.weights).copy()
            weights[start : start + 16 * 64] = 0
            net = SetsActor(weights)
        p = probabilities(net, data)
        ends = probabilities(net, data, True)
        rows.extend(dict(sha256=digest, **row) for row in score(data, p, name, ends))
    _write(folder / f"fixtures{step}.csv", rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), int(sys.argv[4]))
