"""Apply the existing paired strategy exercises to F and Card Head policies."""

import sys
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.opponents import policy_logits
from scripts.sets_direct import load
from scripts.strategy_fixtures import bank, score
from scripts.strategy_interventions import _write, paired_report


@jax.jit
def predict(net, x, mask):
    return jax.nn.softmax(policy_logits(net, x, mask), axis=-1)


def probabilities(net, data, ends=False):
    x = data["obs"]
    m = data["mask"]
    if ends:
        m = m & (np.arange(96) % 6 == 0)
    p = np.concatenate(
        [np.asarray(predict(net, x[i : i + 1024], m[i : i + 1024])) for i in range(0, len(x), 1024)]
    )
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    assert not p[~m].any()
    return p


def main(folder, source):
    jax.config.update("jax_default_matmul_precision", "highest")
    actors = {
        name: load(folder / f"{name}.bin", step)
        for name, step in (("f1", 3000), ("f2", 3000), ("card", 10000))
    }
    data = bank()
    rows = []
    for name, (net, digest) in actors.items():
        rows.extend(
            dict(sha256=digest, **row)
            for row in score(data, probabilities(net, data), name, probabilities(net, data, True))
        )
    _write(folder / "fixtures.csv", rows)

    def policies(root, digest, positions, lambdas, updates):
        for name, (net, _) in actors.items():
            yield {"model": name}, probabilities(net, positions)

    paired_report(source, folder / "tempo.csv", (), (), folder / "denial.csv", policies=policies)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
