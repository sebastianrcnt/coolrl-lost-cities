"""Evaluate native Card Head variants or the Deep Sets actor on paired deals."""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.card_head import CardActor
from lost_cities_jax.deep_sets import SetsActor
from lost_cities_jax.native import load_native
from scripts.pure_arena import op, play, summarize
from scripts.pure_review import replay


def load(path, extras, update=500):
    net, step = load_native(path)
    if extras is None:
        if step != update * 128 or not isinstance(net, SetsActor):
            raise ValueError(path)
        return net
    if (
        step != 500 * 128
        or not isinstance(net, CardActor)
        or set(net.head) != {"shared", "placement", *extras}
        or sum(x.size for x in jax.tree.leaves(net.head)) != 610 * (1 + len(extras))
    ):
        raise ValueError(path)
    # Identical JIT graph for all models. Zero residuals leave logits unchanged.
    for name in ("expedition", "draw"):
        net.head.setdefault(name, jnp.zeros(610, jnp.float32))
    return net


def selfplay(root, update=500):
    """Count timeouts before and after the slowdown in completed training matches."""
    from scripts.past.opening_arena import record

    jax.config.update("jax_default_matmul_precision", "highest")
    bank = op.paired_bank(2026122701, 512)
    with (root / "arena" / "self.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["update", "matches", "rounds", "length", "forced_fraction", "opened"])
        files = [(250, "sets250.bin")] if update == 500 else []
        for step, filename in [*files, (update, "sets.bin")]:
            net = load(root / filename, None, step)
            stats, _ = record(net, net, bank, jax.random.PRNGKey(2026122702))
            n = stats["matches"]
            writer.writerow([step, n, n * 3, stats["length"], stats["forced"], stats["opened"]])
            stream.flush()


def main(root, opponent, sets_only=False, update=500):
    if sets_only and opponent == "self":
        return selfplay(root, update)
    jax.config.update("jax_default_matmul_precision", "highest")
    initial, seats = op.paired_bank(2026122701, {"v4": 4096, "v5": 512}[opponent])
    key = jax.random.PRNGKey(2026122702)
    record = opponent == "v5"
    previous = None
    out = root / "arena"
    with (out / f"{opponent}.csv").open("w") as stream:
        models = (
            [("sets", None)]
            if sets_only
            else [
                ("card", ()),
                ("expedition", ("expedition",)),
                ("both", ("expedition", "draw")),
            ]
        )
        for name, extras in models:
            path = root / f"{name}.bin"
            net = load(path, extras, update)
            valid, total, margin, *trace = jax.device_get(
                play(net, initial, seats, key, opponent, record=record)
            )
            if not valid:
                raise ValueError("Invalid match")
            row = dict(model=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            row.update(summarize(total, margin))
            data = dict(total=total, margin=margin)
            if record:
                moves, steps = trace
                data.update(
                    moves=moves[:steps],
                    seats=np.asarray(seats),
                    decks=np.asarray(initial.deck_orders),
                    coins=np.asarray(initial.coin_flips),
                )
                counts = Counter()
                for game in range(len(margin)):
                    rounds, _ = replay(data, game)
                    for actor in rounds[::2]:
                        counts.update(actor)
                for k in ("pile", "pile_used", "blocked_pick", "early_blocked", "taken", "used"):
                    row[k] = counts[k]
            np.savez_compressed(out / f"{opponent}-{name}.npz", **data)
            wins = (margin > 0).astype(int)
            row["win_change"], row["change_half95"] = (
                op.paired_estimate(wins - previous) if previous is not None else (None, None)
            )
            if previous is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(name, row["win"], row["margin"], row["opens"], flush=True)
            previous = wins


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("opponent", choices=("self", "v4", "v5"))
    parser.add_argument("--sets", action="store_true")
    parser.add_argument("--update", type=int, default=500)
    args = parser.parse_args()
    if args.update <= 0 or (not args.sets and (args.update != 500 or args.opponent == "self")):
        parser.error("Use a positive update. Custom updates and self-play require --sets.")
    main(args.root, args.opponent, args.sets, args.update)
