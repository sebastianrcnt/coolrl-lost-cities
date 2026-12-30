"""Replay the paired CUDA arena, bootstrap whole deals, and export game-level data."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.pure_review import replay

DIAG = ("agree", "fit", "held", "draws", "top_draws", "changed_draws")
RECORD = np.dtype(
    [
        ("decks", "<i4", (3, 60)),
        ("coins", "<i4", 3),
        ("moves", "<i4", 1200),
        ("total", "<i4", 11),
        ("margin", "<i4"),
        ("n", "<i4"),
        ("ranks", "<i4", 4),
        *((k, "<i4") for k in DIAG),
    ]
)


def read(path):
    assert path.stat().st_size % RECORD.itemsize == 0
    records = np.fromfile(path, dtype=RECORD)
    assert len(records) and len(records) % 32 == 0
    for field in ("decks", "coins"):
        assert np.array_equal(records[field][::2], records[field][1::2])
    assert (np.sort(records["decks"]) == np.arange(60)).all()
    assert np.isin(records["coins"], [0, 1]).all()
    moves = records["moves"]
    assert np.all((moves >= 0) == (np.arange(1200) < records["n"][:, None]))
    assert (moves < 96).all()
    return dict(
        decks=records["decks"],
        coins=records["coins"],
        moves=moves.T,
        total=records["total"],
        margin=records["margin"],
        ranks=records["ranks"],
        diag=records[list(DIAG)],
        seats=np.arange(len(records)) % 2,
    )


def summarize(mode, data):
    rows = []
    for i, margin in enumerate(data["margin"]):
        rounds, _ = replay(data, i)
        ranks = data["ranks"][i]
        assert ranks.sum() == sum(s["turns"] for s in rounds[::2])
        if mode == "top1":
            assert not ranks[1:].any()
        row = dict(mode=mode, deal=i // 2, seat=i % 2, margin=margin)
        row.update({f"rank{k}": v for k, v in enumerate(ranks, 1)})
        row.update({k: data["diag"][k][i] for k in DIAG})
        for j, prefix in enumerate(["", "opp_"]):
            stats = sum(rounds[j::2], Counter())
            for key in ("score", "opens", "red", "wagers", "turns"):
                row[prefix + key] = stats[key]
            row[prefix + "bonuses"] = stats["bonus"] // 20
        rows.append(row)
    return rows


def world_count(folder):
    path = folder / "worlds"
    # Original 32-world archives predate the sidecar.
    worlds = int(path.read_text()) if path.exists() else 32
    if worlds not in (32, 128, 512):
        raise ValueError(f"Unexpected world count {worlds}")
    return worlds


def diagnostics(data, worlds):
    turns = int(data["ranks"].sum())
    return {
        k: round(
            int(data["diag"][k].sum()) / turns / (worlds // 2 if k in ("fit", "held") else 1), 5
        )
        for k in DIAG
    }


def main(folder, compare=()):
    worlds = world_count(folder)
    print("Worlds per action", worlds)
    base = read(folder / "top1.bin")
    search = read(folder / "search.bin")
    for field in ("decks", "coins"):
        assert np.array_equal(base[field], search[field])
    n = len(base["margin"])
    ids = np.random.default_rng(42).integers(n // 2, size=(10000, n // 2))

    def interval(x):
        sample = x.reshape(-1, 2).mean(axis=1)[ids].mean(axis=1)
        lo, hi = np.quantile(sample, [0.025, 0.975])
        return f"{x.mean():.3f} [{lo:.3f}, {hi:.3f}]"

    with (folder / "games.csv").open("w", newline="") as f:
        for mode, data in [("top1", base), ("search", search)]:
            rows = summarize(mode, data)
            if mode == "top1":
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            x = data["margin"]
            print(
                mode,
                "W/D/L",
                (x > 0).sum(),
                (x == 0).sum(),
                (x < 0).sum(),
                "win %",
                interval(100 * (x > 0)),
                "margin",
                interval(x),
            )
            ranks = data["ranks"].sum(axis=0)
            print("ranks", ranks, "percent", np.round(100 * ranks / ranks.sum(), 2))
            print(diagnostics(data, worlds))
            for prefix in ("", "opp_"):
                print(
                    prefix or "candidate",
                    {
                        k: round(sum(r[prefix + k] for r in rows) / (3 * n), 4)
                        for k in ("opens", "red", "wagers", "bonuses", "turns")
                    },
                )
    a, b = search["margin"], base["margin"]
    print("delta win pp", interval(100 * (a > 0) - 100 * (b > 0)), "margin", interval(a - b))
    for other in compare:
        ref = read(other / "search.bin")
        for field in ("decks", "coins"):
            assert np.array_equal(search[field], ref[field])
        b = ref["margin"]
        print(
            worlds,
            "minus",
            world_count(other),
            "win pp",
            interval(100 * (a > 0) - 100 * (b > 0)),
            "margin",
            interval(a - b),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compare", nargs="+", type=Path, default=[])
    args = parser.parse_args()
    main(args.folder, args.compare)
