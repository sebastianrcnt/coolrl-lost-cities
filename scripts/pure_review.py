"""Reconstruct three rounds from recorded actions, cross-check scores, export sample games."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def rank(card):
    return card % 12 - 1 if card % 12 >= 3 else 0


def label(card):
    return "빨파초금보"[card // 12] + str(rank(card) or "투")


def score(col):
    if not col:
        return 0
    return (sum(map(rank, col)) - 20) * (1 + sum(rank(c) == 0 for c in col)) + 20 * (len(col) >= 8)


def gain(col, card):
    if col and rank(col[-1]) and rank(card) <= rank(col[-1]):
        return None
    return score(col + [card]) - score(col)


def replay(data, game, detail=False, *, observer=None):
    seat = int(data["seats"][game])
    carry = [0, 0]
    actions = iter(int(a) for a in data["moves"][:, game] if a >= 0)
    rounds, history = [], []
    for r, deck in enumerate(data["decks"][game].tolist()):
        p = int(data["coins"][game, r]) if carry[0] == carry[1] else int(carry[1] > carry[0])
        hands = [deck[:8], deck[8:16]]
        cols = [[[] for _ in range(5)] for _ in range(2)]
        piles = [[] for _ in range(5)]
        ptr = 16
        source = {}
        stats = [Counter(), Counter()]
        for turn in range(1, 401):
            a = next(actions)
            hand = sorted(hands[p])
            card = hand[a // 12]
            c = card // 12
            discard = (a % 12) >= 6
            src = a % 6
            own, opp = cols[p], cols[1 - p]
            s = stats[p]
            s["turns"] += 1
            origin = source.pop(card, None)
            before = 60 - ptr
            if observer is not None:
                observer(
                    game,
                    r + 1,
                    turn,
                    int(p != seat),
                    before,
                    carry[p] - carry[1 - p],
                    hand,
                    own,
                    opp,
                    card,
                    discard,
                    src,
                    piles,
                )
            if before == 1:
                best, alt = max(
                    [(0, -1)]
                    + [
                        (gain(own[x // 12], x), x)
                        for x in hand
                        if gain(own[x // 12], x) is not None
                    ]
                )
                if r == 2:
                    lead = carry[p] - carry[1 - p] + sum(map(score, own)) - sum(map(score, opp))
                    s["winning_end_available"] = max(
                        s["winning_end_available"], int(lead + best > 0)
                    )
                if not src:
                    s["ends"] += 1
                    s["missed"] += best - (0 if discard else gain(own[c], card))
            if discard:
                piles[c].append((card, p, turn))
                s["discards"] += 1
                s["feedable"] += int(bool(opp[c]) and rank(card) > rank(opp[c][-1]))
                if before > 1 or src:
                    playable = gain(opp[c], card) is not None
                    if rank(card) >= 8:
                        s["high_discards"] += 1
                        s["high_live"] += playable
                        s["high_open"] += playable and bool(opp[c])
                    if rank(card) == 0:
                        s["wager_discards"] += 1
                        s["wager_live"] += playable
            else:
                assert gain(own[c], card) is not None
                if origin and origin[0] != p:
                    s["used"] += 1
                    s["used_pips"] += rank(card)
                    s["used_wagers"] += rank(card) == 0
                    s["used_high"] += rank(card) >= 8
                if origin:
                    s["pile_used"] += 1
                own[c].append(card)
            if src:
                drawn, owner, when = piles[src - 1].pop()
                assert drawn != card
                source[drawn] = (owner, when, turn)
                s["pile"] += 1
                s["taken"] += owner != p
                if owner != p:
                    s["taken_high"] += rank(drawn) >= 8
                    s["taken_wagers"] += rank(drawn) == 0
                blocked = gain(own[drawn // 12], drawn) is None
                s["blocked_pick"] += blocked
                s["dead_pick"] += blocked and gain(opp[drawn // 12], drawn) is None
                s["early_blocked"] += blocked and before > 10
            else:
                drawn = deck[ptr]
                ptr += 1
                s["stock"] += 1
            if detail:
                history.append(
                    dict(
                        game=game,
                        round=r + 1,
                        turn=turn,
                        stock=before,
                        player="PPO" if p == seat else "Expert",
                        hand=" ".join(map(label, hand)),
                        move="버림" if discard else "원정",
                        card=label(card),
                        draw="더미" if src else "덱",
                        drawn=label(drawn),
                        dead=int(blocked and gain(opp[drawn // 12], drawn) is None) if src else "",
                        discarded_at=origin[1] if origin else "",
                        picked_at=origin[2] if origin else "",
                        from_opponent=int(origin[0] != p) if origin else "",
                        best_end=label(alt) if before == 1 and not src and best > 0 else "",
                        gap=s["missed"] if before == 1 and not src else "",
                    )
                )
            hands[p].remove(card)
            hands[p].append(drawn)
            if ptr == 60:
                break
            p = 1 - p
        for player in [seat, 1 - seat]:
            s = stats[player]
            for col in cols[player]:
                if not col:
                    continue
                pip = sum(map(rank, col))
                w = sum(rank(i) == 0 for i in col)
                s["opens"] += 1
                s["pips"] += pip
                s["wagers"] += w
                s["multiple"] += (pip - 20) * w
                s["bonus"] += 20 * (len(col) >= 8)
                s["score"] += score(col)
                s["loss"] += min(0, score(col))
                s["profit"] += max(0, score(col))
                s["red"] += score(col) < 0
            assert s["score"] == s["pips"] - 20 * s["opens"] + s["multiple"] + s["bonus"]
            carry[player] += s["score"]
            rounds.append(s)
    assert next(actions, None) is None
    assert carry[seat] - carry[1 - seat] == data["margin"][game]
    assert carry[seat] == data["total"][game, 10]
    for code, player in enumerate([seat, 1 - seat]):
        final = rounds[4 + code]
        final["missed_winning_end"] = int(
            final["winning_end_available"] and carry[player] <= carry[1 - player]
        )
    for field, col in (("opens", 1), ("red", 3), ("wagers", 7)):
        assert sum(s[field] for s in rounds[::2]) == data["total"][game, col]
    return rounds, history


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
            restval=0,
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arena", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--games", type=int, nargs="*", default=[])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    summary = []
    for rival, lam in (("v4", "60"), ("v4", "70"), ("v5", "60"), ("v5", "70")):
        path = args.arena / f"{rival}-1000-{lam}-moves.npz"
        data = dict(np.load(path))
        if not data["matched"].all():
            raise ValueError(path)
        games = []
        for g, m in enumerate(data["margin"]):
            rounds, history = replay(data, g, g in args.games and rival == "v5")
            if history:
                write(args.out / f"{rival}-{lam}-{g}.csv", history)
            for i, s in enumerate(rounds):
                games.append(dict(game=g, margin=int(m), round=i // 2 + 1, player=i % 2, **s))
        write(args.out / f"{rival}-{lam}-rounds.csv", games)
        for p in [0, 1]:
            group = games[p::2]
            keys = sorted({k for row in group for k in row} - {"game", "margin", "round", "player"})
            summary.append(
                dict(
                    rival=rival,
                    lam=lam,
                    player=p,
                    rounds=len(group),
                    **{k: sum(r.get(k, 0) for r in group) / len(group) for k in keys},
                )
            )
    write(args.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
