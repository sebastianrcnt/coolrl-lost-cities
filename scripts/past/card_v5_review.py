"""Count discard transfers from the preserved V5 trace format and a matched 128-game set."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.past.gae_review import group
from scripts.pure_review import gain, rank, score, write


def game_counts(trace, expected):
    stats = [Counter(), Counter()]
    cols = [[[] for _ in range(5)] for _ in range(2)]
    piles = [[] for _ in range(5)]
    held = {}
    rd = 0
    for (
        who,
        move,
        card,
        drawn,
        ptr,
        length,
        wagers,
        top,
        _,
        rival_len,
        _,
        r,
        end,
        active,
    ) in trace.tolist():
        if not active:
            break
        c = card // 12
        col = cols[who][c]
        opp = cols[1 - who][c]
        assert r == rd and len(col) == length and len(opp) == rival_len
        assert top == (rank(opp[-1]) if opp else 0)
        assert wagers == sum(rank(x) == 0 for x in col)
        s = stats[who]
        owner = held.pop(card, None)
        src = move % 6
        if move % 12 >= 6:
            piles[c].append((card, who))
            if ptr != 59 or src:
                if rank(card) >= 8:
                    s["high_discards"] += 1
                    s["high_live"] += rank(card) > top
                    s["high_open"] += rank(card) > top and bool(opp)
                if not rank(card):
                    s["wager_discards"] += 1
                    s["wager_live"] += top == 0
        else:
            assert gain(col, card) is not None
            col.append(card)
            if owner == 1 - who:
                s["used"] += 1
                s["used_high"] += rank(card) >= 8
                s["used_wagers"] += not rank(card)
        if src:
            x, owner = piles[src - 1].pop()
            assert x == drawn and x != card
            held[x] = owner
            if owner != who:
                s["taken_high"] += rank(x) >= 8
                s["taken_wagers"] += not rank(x)
        if end:
            for i in (0, 1):
                for stack in cols[i]:
                    points = score(stack)
                    stats[i]["score"] += points
                    stats[i]["profit"] += max(0, points)
                    stats[i]["loss"] += min(0, points)
                    stack.clear()
            held.clear()
            for pile in piles:
                pile.clear()
            rd += 1
    if rd != 3 or [s["score"] for s in stats] != list(expected):
        raise ValueError("Trace did not reproduce the three-round scores")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("saved", type=Path)
    parser.add_argument("arena", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--examples", nargs="*", default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in ["sample", "top"]:
        for i in range(8):
            stats = [Counter(), Counter()]
            with np.load(args.saved / mode / f"held{i}.npz") as f:
                trace, ppo, v5 = f["r"], f["b"], f["a"]
            assert len(ppo) == 512 and trace.shape[1] == 512
            for g in range(len(ppo)):
                for p, s in enumerate(game_counts(trace[:, g], (ppo[g], v5[g]))):
                    stats[p].update(s)
            for p, s in enumerate(stats):
                rows.append(
                    dict(
                        mode=mode,
                        batch=i,
                        player="V5" if p else "PPO",
                        games=len(ppo),
                        wins=int(((v5 > ppo) if p else (ppo > v5)).sum()),
                        **s,
                    )
                )
    write(args.out / "held.csv", rows)
    path = args.arena / "card-10000-0.npz"
    with np.load(path) as f, np.load(args.arena / "standard-3000-1.npz") as ref:
        for field in ("seats", "decks", "coins"):
            np.testing.assert_array_equal(f[field], ref[field])
        margin = f["margin"]
    counts = group(path, args.examples, args.out)
    write(
        args.out / "matched.csv",
        [
            dict(
                player="V5" if p else "PPO",
                games=len(margin),
                wins=int(((margin < 0) if p else (margin > 0)).sum()),
                **s,
            )
            for p, s in enumerate(counts)
        ],
    )


if __name__ == "__main__":
    main()
