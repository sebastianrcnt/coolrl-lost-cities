"""Summarize the 2x2 Deep Sets comparison, pairing seats and deals before contrasts."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from lost_cities_jax.deep_sets import VARIANTS, SetsActor
from lost_cities_jax.native import load_native
from lost_cities_jax.opponents import paired_estimate
from scripts.pure_arena import summarize

# Contrasts on match outcomes, not weighted by the number of rounds or actions.
CONTRASTS = {
    "B-A": [-1, 1, 0, 0],
    "C-A": [-1, 0, 1, 0],
    "D-B": [0, -1, 0, 1],
    "D-C": [0, 0, -1, 1],
    "C-B": [0, -1, 1, 0],
    "D-A": [-1, 0, 0, 1],
    "(D-B)-(C-A)": [1, -1, -1, 1],
}


def compare(margins, *, concat=False):
    if margins.ndim != 2 or len(margins) not in (4, 5) or margins.shape[1] % 2:
        raise ValueError("Provide four paired results and optionally one accelerated D")
    contrasts = CONTRASTS
    if concat:
        if len(margins) != 4:
            raise ValueError("Expected A C E F for the pooling comparison")
        contrasts = {
            "E-A": [-1, 0, 1, 0],
            "F-C": [0, -1, 0, 1],
            "F-E": [0, 0, -1, 1],
            "(F-C)-(E-A)": [1, -1, -1, 1],
        }
    elif len(margins) == 5:
        contrasts = {name: [*coeff, 0] for name, coeff in CONTRASTS.items()}
        contrasts["D-fast minus D"] = [0, 0, 0, -1, 1]
    for name, coeff in contrasts.items():
        win, win_half = paired_estimate(coeff @ (margins > 0))
        lead, lead_half = paired_estimate(coeff @ margins)
        yield dict(contrast=name, win=win, win_half95=win_half, lead=lead, lead_half95=lead_half)


def write(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", nargs=4, type=Path, help="Arena parents A B C D or A C E F")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--fast", type=Path, help="Matching PPO500 D run with fast kernels")
    options.add_argument("--concat", action="store_true", help="Compare A C E F in that order")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    selfplay, contrasts = [], []
    for opponent, games in (("v4", 8192), ("v5", 1024)):
        rows, margins = [], []
        reference = None
        runs = dict(zip("ACEF" if args.concat else "ABCD", args.runs, strict=True))
        if args.fast:
            runs["D-fast"] = args.fast
        for model, root in runs.items():
            i = "ABCDEF".index(model[0])
            path = root / "sets.bin"
            actor, step = load_native(path)
            if (
                not isinstance(actor, SetsActor)
                or step != 64000
                or actor.weights.size != VARIANTS[i].count
            ):
                raise ValueError(path)
            arena = root / "arena"
            with (arena / f"{opponent}.csv").open() as f:
                (row,) = list(csv.DictReader(f))
            if row["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("Wrong evaluation checkpoint")
            with np.load(arena / f"{opponent}-sets.npz") as f:
                margin = f["margin"]
                if len(margin) != games:
                    raise ValueError("Unexpected game count")
                for field, val in summarize(f["total"], margin).items():
                    np.testing.assert_allclose(float(row[field]), val)
                margins.append(margin)
                if opponent == "v5":
                    bank = tuple(f[k] for k in ("decks", "seats", "coins"))
                    if reference is None:
                        reference = bank
                    for x, y in zip(bank, reference, strict=True):
                        np.testing.assert_array_equal(x, y)
                    with (arena / "self.csv").open() as stream:
                        selfplay.extend(dict(model=model, **r) for r in csv.DictReader(stream))
            row["model"] = model
            del row["win_change"], row["change_half95"]
            rows.append(row)
        write(args.out / f"{opponent}.csv", rows)
        delta = compare(np.stack(margins), concat=args.concat)
        contrasts.extend(dict(opponent=opponent, **c) for c in delta)
    write(args.out / "self.csv", selfplay)
    write(args.out / "contrasts.csv", contrasts)


if __name__ == "__main__":
    main()
