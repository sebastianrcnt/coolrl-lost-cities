"""Join first-run arena and probe results, keeping repeat files identifiable."""

import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.pure_arena import op, summarize
from scripts.pure_review import replay


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(path, row):
    with np.load(path) as data:
        total, margin = data["total"], data["margin"]
        if "seats" in data:
            n = len(margin) // 2
            np.testing.assert_array_equal(data["seats"], np.repeat([0, 1], n))
            for key in ("decks", "coins"):
                x = data[key]
                np.testing.assert_array_equal(x[:n], x[n:])
    stats = summarize(total, margin)
    for field, value in stats.items():
        np.testing.assert_allclose(float(row[field]), value)
    return stats, (margin > 0).astype(float)


def breakdown(path, run, opponent):
    """Reconstruct the scoring components for each player, including the rival."""
    with np.load(path) as raw:
        data = dict(raw)
    totals = [Counter(), Counter()]
    count = len(data["margin"])
    for game in range(count):
        rounds, _ = replay(data, game)
        for i, row in enumerate(rounds):
            totals[i % 2].update(row)
    for name, stats in zip(("length", opponent), totals, strict=True):
        yield dict(
            run=run,
            opponent=opponent,
            side=name,
            games=count,
            base=(stats["pips"] - 20 * stats["opens"]) / count,
            wager=stats["multiple"] / count,
            bonus=stats["bonus"] / count,
            score=stats["score"] / count,
            opens=stats["opens"] / (3 * count),
            negative_share=stats["red"] / stats["opens"],
        )


def main(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    arena, probes, direct, hashes = [], [], [], []
    for step in range(500, 3001, 500):
        paths = {name: folder / f"{name}{step}" for name in ("F", "length")}
        expected = {name: digest(p / "sets.bin") for name, p in paths.items()}
        for run in ("state",) if step == 500 else ("state", "repeat"):
            data = rows(folder / run / f"fixtures{step}.csv")
            if run == "repeat":
                suffix = "" if step == 3000 else f".update{step}"
                repeated = digest(folder / "trainer" / f"repeat.bin{suffix}")
            else:
                repeated = expected["length"]
            for row in data:
                if row["sha256"] != (expected["F"] if row["model"] == "F" else repeated):
                    raise ValueError("Exercise checkpoint mismatch")
                probes.append(dict(run=run, update=step, **row))
        if step != 500:
            hashes.append(
                dict(
                    update=step,
                    sha256=expected["length"],
                    repeat_sha256=repeated,
                    identical=repeated == expected["length"],
                )
            )
        for opponent in ("v4", "v5"):
            wins = []
            for name, path in paths.items():
                source = path / "arena"
                (row,) = rows(source / f"{opponent}.csv")
                if row["sha256"] != expected[name]:
                    raise ValueError("Arena checkpoint mismatch")
                stats, won = verified(source / f"{opponent}-sets.npz", row)
                wins.append(won)
                diff = op.paired_estimate(wins[-1] - wins[0]) if name == "length" else ("", "")
                arena.append(
                    dict(
                        update=step,
                        model=name,
                        opponent=opponent,
                        sha256=expected[name],
                        **stats,
                        delta_vs_F=diff[0],
                        delta_half95=diff[1],
                    )
                )
    base = folder / "direct"
    points = []
    for run in ("state",) if hashes[-1]["identical"] else ("state", "repeat"):
        for row in rows(base / "arena" / f"{run}.csv"):
            step, rival = int(row["update"]), row["opponent"]
            if row["sha256"] != digest(base / f"{run}{step}.bin") or row["rival_sha256"] != digest(
                base / f"{rival}.bin"
            ):
                raise ValueError("Direct checkpoint mismatch")
            trace = base / "arena" / f"{run}{step}-{rival}.npz"
            verified(trace, row)
            if step == 3000:
                points.extend(breakdown(trace, run, rival))
                np.testing.assert_allclose(
                    points[-2]["score"] - points[-1]["score"], float(row["margin"])
                )
            direct.append(dict(run=run, **row))
    write(out / "points.csv", points)
    write(out / "arena.csv", arena)
    write(out / "fixtures.csv", probes)
    write(out / "direct.csv", direct)
    write(out / "checkpoints.csv", hashes)
    write(out / "threshold.csv", rows(folder / "threshold.csv"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
