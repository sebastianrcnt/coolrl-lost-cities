"""Evaluate length-input checkpoints against both original F3000 files."""

import csv
import hashlib
import sys
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.deep_sets import VARIANTS
from scripts.pure_arena import op, play, summarize
from scripts.past.suit_arena import load


def read(path, step, variant):
    net = load(path, None, step)
    if net.weights.size != VARIANTS[variant].count:
        raise ValueError(f"Unexpected network in {path}")
    return net, hashlib.sha256(path.read_bytes()).hexdigest()


def main(folder, mode):
    jax.config.update("jax_default_matmul_precision", "highest")
    initial, seats = op.paired_bank(2026122701, 4096)
    key = jax.random.PRNGKey(2026122702)
    out = folder / "arena"
    opponents = {name: read(folder / f"{name}.bin", 3000, 5) for name in ("f1", "f2")}
    steps = [3000] if mode == "repeat" else range(500, 3001, 500)
    with (out / f"{mode}.csv").open("w") as stream:
        writer = None
        for step in steps:
            net, digest = read(folder / f"{mode}{step}.bin", step, 8)
            for name, (other, rival) in opponents.items():
                valid, total, margin, moves, count = jax.device_get(
                    play(net, initial, seats, key, "direct", record=True, other=other)
                )
                if not valid:
                    raise ValueError("Incomplete or illegal game")
                row = dict(update=step, opponent=name, sha256=digest, rival_sha256=rival)
                row.update(summarize(total, margin))
                np.savez_compressed(
                    out / f"{mode}{step}-{name}.npz",
                    total=total,
                    margin=margin,
                    moves=moves[:count],
                    seats=seats,
                    decks=initial.deck_orders,
                    coins=initial.coin_flips,
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(step, name, row["win"], row["margin"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
