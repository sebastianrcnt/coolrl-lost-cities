"""Replay the paired CUDA arena, bootstrap whole deals, and export game-level data."""

import argparse
import csv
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


def summarize(mode, data, stock=44):
    rows = []
    for i, margin in enumerate(data["margin"]):
        searched = 0

        def count_search(game, round_id, turn, other, remaining, *args):
            nonlocal searched
            searched += int(not other and remaining <= stock)

        rounds, _ = replay(data, i, observer=count_search if mode == "search" else None)
        ranks = data["ranks"][i]
        assert ranks.sum() == sum(s["turns"] for s in rounds[::2])
        if mode == "top1":
            assert not ranks[1:].any()
        assert ranks[1:].sum() <= searched
        row = dict(mode=mode, deal=i // 2, seat=i % 2, margin=margin, searched=searched)
        row.update({f"rank{k}": v for k, v in enumerate(ranks, 1)})
        row.update({k: data["diag"][k][i] for k in DIAG})
        for j, prefix in enumerate(["", "opp_"]):
            side = rounds[j::2]
            for key in ("score", "opens", "red", "wagers", "turns"):
                row[prefix + key] = sum(r[key] for r in side)
            row[prefix + "bonuses"] = sum(r["bonus"] for r in side) // 20
        assert row["score"] - row["opp_score"] == margin
        rows.append(row)
    return rows


def world_count(folder):
    path = folder / "worlds"
    # Original 32-world archives predate the sidecar.
    worlds = int(path.read_text()) if path.exists() else 32
    if worlds not in (32, 128, 512):
        raise ValueError(f"Unexpected world count {worlds}")
    return worlds


def diagnostics(data, worlds, searched=None):
    turns = int(data["ranks"].sum())
    result = {}
    for k in DIAG:
        count = searched if searched is not None and k in ("agree", "fit", "held") else turns
        divisor = count * (worlds // 2 if k in ("fit", "held") else 1)
        result[k] = round(int(data["diag"][k].sum()) / divisor, 5) if divisor else None
    return result


def stock_limit(folder):
    path = folder / "stock"
    stock = int(path.read_text()) if path.exists() else 44
    if not 1 <= stock <= 44:
        raise ValueError("Invalid stock threshold")
    return stock


def main(folder, compare=()):
    worlds = world_count(folder)
    stock = stock_limit(folder)
    print("Worlds per action", worlds, "stock threshold", stock)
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
            rows = summarize(mode, data, stock)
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
            searched = sum(r["searched"] for r in rows)
            print("searched", searched, diagnostics(data, worlds, searched))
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
            f"{worlds} worlds at stock <= {stock}",
            "minus",
            f"{world_count(other)} worlds at stock <= {stock_limit(other)}",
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
