"""Separate the focal and rival score changes when replacing a fifth eight."""

import argparse
import csv
import json
from pathlib import Path

import jax
import numpy as np
from eval_eight import play
from summarize_finish import ci
from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native


def measure(cfg):
    for name in cfg["targets"]:
        path, u = cfg["models"][name]
        net, steps = load_native(Path(path))
        assert steps == 128 * u
        samples = []
        for i in range(cfg["reps"]):
            seed = cfg["seed"] + 2 * i
            env, seats = op.paired_bank(seed, cfg["pairs"])
            key = jax.random.PRNGKey(seed + 1)
            trials = []
            for mode in (0, 2, 5, 6):
                a, b, _, changed, ok = jax.device_get(play(net, env, seats, key, mode))
                assert ok
                trials.append(np.stack([a, b, changed]))
            samples.append(trials)
        base, mask, skip, discard = np.stack(samples, axis=1)
        for label, out in zip(("veto", "skip", "discard"), (mask, skip, discard), strict=True):
            a, b, changed = (out - base).transpose(1, 0, 2)
            assert np.array_equal(changed, mask[:, 2])
            assert ((changed != 0) | ((a == 0) & (b == 0))).all()
            score = a - b
            yield dict(
                name=name,
                method=label,
                games=a.size,
                changed=changed.sum(),
                delta=score.mean(),
                half=ci(score),
                our=a.mean(),
                rival=b.mean(),
                affected_our=a.sum() / changed.sum(),
                affected_rival=b.sum() / changed.sum(),
                affected_delta=score.sum() / changed.sum(),
            )
        print(name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = list(measure(json.loads(a.config.read_text())))
    with a.output.open("w") as f:
        w = csv.DictWriter(f, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
