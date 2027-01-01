"""Summarize opponent discard transfers in standard and minimal PPO vs Expert V5."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.pure_review import replay, write


def group(path, examples, out):
    with np.load(path) as f:
        data = dict(f)
    if len(data["margin"]) != 128:
        raise ValueError(path)
    stats = [Counter(), Counter()]
    for game in range(len(data["margin"])):
        key = f"{path.stem}-{game}"
        rounds, history = replay(data, game, key in examples)
        for i, row in enumerate(rounds):
            stats[i % 2].update(row)
        if history:
            write(out / f"{key}.csv", history)
    for p in (0, 1):
        s = stats[p]
        other = stats[1 - p]
        if not (
            s["used_high"] <= s["taken_high"] <= other["high_discards"]
            and s["used_wagers"] <= s["taken_wagers"] <= other["wager_discards"]
            and s["used_high"] <= other["high_live"]
            and s["used_wagers"] <= other["wager_live"]
        ):
            raise ValueError(path)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arena", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--examples", nargs="*", default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    reference = None
    for model, step in (("pure", 1000), ("standard", 1000), ("standard", 3000)):
        for seed in range(5) if model == "pure" else range(1, 6):
            path = args.arena / f"{model}-{step}-{seed}.npz"
            with np.load(path) as f:
                bank = tuple(f[k] for k in ("decks", "coins", "seats"))
                if reference is None:
                    reference = bank
                for a, b in zip(reference, bank, strict=True):
                    np.testing.assert_array_equal(a, b)
                margin = f["margin"]
            for i, counts in enumerate(group(path, args.examples, args.out)):
                rows.append(
                    dict(
                        model=model,
                        step=step,
                        seed=seed,
                        player="PPO" if not i else "V5",
                        games=len(margin),
                        rounds=3 * len(margin),
                        wins=int(((margin if not i else -margin) > 0).sum()),
                        **counts,
                    )
                )
    write(args.out / "counts.csv", rows)


if __name__ == "__main__":
    main()
