"""Play both F PPO3000 checkpoints against the same Card Head PPO10000."""

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.card_head import CardActor
from lost_cities_jax.deep_sets import VARIANTS, SetsActor
from lost_cities_jax.native import load_native
from scripts.pure_arena import op, play, summarize
from scripts.pure_review import replay


def review(root):
    """Check the recorded actions independently, preserving matched deals."""
    out = root / "arena"
    previous = None
    rows = []
    with (out / "direct.csv").open() as f:
        matches = list(csv.DictReader(f))
    if len(matches) != 2:
        raise ValueError("Expected both F checkpoints")
    for i, match in enumerate(matches, 1):
        with np.load(out / f"f{i}.npz") as trace:
            data = dict(trace)
        seats = data["seats"]
        n = len(seats) // 2
        np.testing.assert_array_equal(seats, np.repeat([0, 1], n))
        for k in ("decks", "coins"):
            np.testing.assert_array_equal(data[k][:n], data[k][n:])
            if previous is not None:
                np.testing.assert_array_equal(previous[k], data[k])
        for field, value in summarize(data["total"], data["margin"]).items():
            np.testing.assert_allclose(float(match[field]), value)
        totals = [Counter(), Counter()]
        for game in range(len(seats)):
            rounds, _ = replay(data, game)
            for j, stats in enumerate(rounds):
                totals[j % 2].update(stats)
        count = 3 * len(seats)
        for side, stats in zip(("F", "Card"), totals, strict=True):
            rows.append(
                dict(
                    match=match["model"],
                    side=side,
                    rounds=count,
                    score=stats["score"] / count,
                    base_points=(stats["pips"] - 20 * stats["opens"]) / count,
                    extra_wager_points=stats["multiple"] / count,
                    bonus_points=stats["bonus"] / count,
                    opens=stats["opens"] / count,
                    negative_share=stats["red"] / stats["opens"],
                    bonuses=stats["bonus"] / (20 * count),
                    wagers=stats["wagers"] / count,
                    pile=stats["pile"] / count,
                    pile_used=stats["pile_used"] / count,
                    pile_use_rate=stats["pile_used"] / stats["pile"] if stats["pile"] else None,
                )
            )
        previous = data
    with (out / "rounds.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(path, update):
    actor, step = load_native(path)
    if step != update * 128:
        raise ValueError(path)
    if update == 3000:
        if not isinstance(actor, SetsActor) or actor.weights.size != VARIANTS[5].count:
            raise ValueError(path)
    elif not isinstance(actor, CardActor) or set(actor.head) != {"shared", "placement"}:
        raise ValueError(path)
    return actor, hashlib.sha256(path.read_bytes()).hexdigest()


def main(root):
    jax.config.update("jax_default_matmul_precision", "highest")
    initial, seats = op.paired_bank(2026122701, 4096)
    key = jax.random.PRNGKey(2026122702)
    card, card_hash = load(root / "card.bin", 10000)
    out = root / "arena"
    with (out / "direct.csv").open("w") as f:
        for i in (1, 2):
            actor, digest = load(root / f"f{i}.bin", 3000)
            valid, totals, margin, moves, steps = jax.device_get(
                play(actor, initial, seats, key, "direct", record=True, other=card)
            )
            if not valid:
                raise ValueError("Illegal action, unfinished game or score mismatch")
            row = dict(model=f"F3000-{i}", sha256=digest, card_sha256=card_hash)
            row.update(summarize(totals, margin))
            np.savez_compressed(
                out / f"f{i}.npz",
                total=totals,
                margin=margin,
                moves=moves[:steps],
                seats=seats,
                decks=initial.deck_orders,
                coins=initial.coin_flips,
            )
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row["model"], row["win"], row["margin"], flush=True)
    review(root)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
