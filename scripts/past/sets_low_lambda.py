"""Evaluate unmodified F policies at low GAE lambda on matched V4 and mirror games."""

import csv
import hashlib
import sys
from pathlib import Path

import jax

from lost_cities_jax.deep_sets import VARIANTS
from scripts.pure_arena import op, play, summarize
from scripts.past.suit_arena import load


def main(folder, paths, deals):
    jax.config.update("jax_default_matmul_precision", "highest")
    initial, seats = op.paired_bank(2026122701, deals)
    key = jax.random.PRNGKey(2026122702)
    for path in paths:
        step = 250 if path.name.endswith(".update250") else 500
        net = load(path, None, step)
        if net.weights.size != VARIANTS[5].count:
            raise ValueError(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = []
        for rival in ("v4", "self"):
            selfplay = rival == "self"
            valid, totals, margin, moves, steps = jax.device_get(
                play(
                    net,
                    initial,
                    seats,
                    key,
                    "direct" if selfplay else "v4",
                    record=True,
                    other=net if selfplay else None,
                )
            )
            if not valid:
                raise ValueError("Invalid match")
            stats = summarize(totals, margin)
            row = dict(
                update=step,
                opponent=rival,
                sha256=digest,
                **stats,
                turns_per_round=(moves[:steps] >= 0).sum() / (3 * len(seats)),
                forced_fraction=stats["forced_rounds"] / (3 * len(seats)),
            )
            rows.append(row)
            print(
                step,
                rival,
                *(
                    round(row[k], 4)
                    for k in ("win", "margin", "opens", "turns_per_round", "forced_fraction")
                ),
                flush=True,
            )
        with (folder / f"{path.name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(Path, sys.argv[3:])), int(sys.argv[2]))
