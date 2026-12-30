"""Opportunity counts and first examples from the F arena replays."""

import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.pure_review import gain, label, rank, replay, score, write


def end_options(hand, own):
    # Remove only the incremental bonus or multiplier on this move.
    values = {-1: (0, 0, 0)}
    for x in hand:
        col = own[x // 12]
        delta = gain(col, x)
        if delta is not None:
            values[x] = (
                delta,
                delta - 20 * (len(col) == 7),
                delta - rank(x) * sum(rank(y) == 0 for y in col),
            )
    return values


def flips(options, index):
    actual = max(v[0] for v in options.values())
    reduced = max(v[index] for v in options.values())
    return not any(v[0] == actual and v[index] == reduced for v in options.values())


def review(job):
    name, path = job
    with np.load(path) as raw:
        data = dict(raw)
    counters = [Counter(), Counter()]
    examples = {}
    initial = []
    races = {}

    def observe(game, r, t, side, n, carry, hand, own, opp, card, discard, src, piles):
        s = counters[side]
        c = card // 12

        def save(kind):
            if side or kind in examples:
                return

            def show(cards):
                return " ".join(map(label, cards))

            examples[kind] = dict(
                run=name,
                kind=kind,
                game=game,
                round=r,
                turn=t,
                stock=n,
                lead=carry + sum(map(score, own)) - sum(map(score, opp)),
                hand=show(hand),
                own=show(sum(own, [])),
                opp=show(sum(opp, [])),
                tops=show([p[-1][0] for p in piles if p]),
                play=("버림" if discard else "등록") + label(card),
                draw=label(piles[src - 1][-1][0]) if src else "덱",
                final_margin=int(data["margin"][game]),
            )

        for color, col in enumerate(own):
            if len(col) not in (6, 7) or (r, side, color, len(col)) in races:
                continue
            floor = rank(col[-1])
            if any(x // 12 == color and rank(x) > floor for x in hand):
                tag = f"have{len(col) + 1}"
                races[r, side, color, len(col)] = (s, tag, col, n)
                s[tag] += 1
                s[tag + "_now"] += not discard and c == color
                if n <= 4:
                    s[tag + "_late"] += 1
                    s[tag + "_late_now"] += not discard and c == color
        if t <= 2:
            for color in range(5):
                ranks = sorted(rank(x) for x in hand if x // 12 == color)
                if len(ranks) == 3 and ranks[0] == 0 and ranks[1] > 0:
                    tier = "weak" if sum(ranks) <= 10 else "strong" if sum(ranks) >= 15 else "mid"
                    initial.append((s, tier, own[color]))
                    s[tier] += 1
                    played = not discard and c == color and not rank(card)
                    s[tier + "_bet"] += played
                    if played:
                        save(tier + "_bet")
        if not discard and rank(card):
            floor = rank(own[c][-1]) if own[c] else 0
            legal = [rank(x) for x in hand if x // 12 == c and rank(x) > floor]
            if len(legal) >= 2:
                stage = "early" if n >= 20 else "late" if n <= 4 else "middle"
                s[stage] += 1
                s[stage + "_skip"] += rank(card) > min(legal)
                if rank(card) > min(legal):
                    save(stage + "_skip")
        if discard and rank(card) and (n > 1 or src) and own[c] and rank(own[c][-1]) > rank(card):
            # Compare only dead numbers, with both opposing columns already numbered.
            candidates = [
                x
                for x in hand
                if rank(x)
                and own[x // 12]
                and rank(own[x // 12][-1]) > rank(x)
                and opp[x // 12]
                and rank(opp[x // 12][-1])
                and x // 12 != src - 1
            ]
            safe = [x for x in candidates if rank(opp[x // 12][-1]) > rank(x)]
            if card in candidates and safe and len(safe) < len(candidates):
                s["choice"] += 1
                s["random_safe"] += len(safe) / len(candidates)
                s["safe"] += card in safe
                if len(candidates) == 2 and rank(candidates[0]) == rank(candidates[1]):
                    s["equal"] += 1
                    s["equal_safe"] += card in safe
                    save("equal_safe" if card in safe else "equal_feed")
                save("safe" if card in safe else "feed")
                if card not in safe and rank(card) >= 8:
                    save("feed_high")
        if src:
            picked = piles[src - 1][-1][0]
            if (
                gain(own[src - 1] + ([card] if not discard and c == src - 1 else []), picked)
                is None
                and gain(opp[src - 1], picked) is None
            ):
                s["dead_final_four"] += n <= 4
                s["dead_first"] += n > 10
        if n == 1 and r == 3 and sum(bool(p) for p in piles) >= 2:
            best = max(v[0] for v in end_options(hand, own).values())
            tier = (
                "ahead"
                if carry + sum(map(score, own)) - sum(map(score, opp)) + best > 0
                else "behind"
            )
            s[tier] += 1
            s[tier + "_close"] += not src
        if n == 1 and src and r == 3:
            best = max(v[0] for v in end_options(hand, own).values())
            if carry + sum(map(score, own)) - sum(map(score, opp)) + best > 0:
                s["continued_win_turns"] += 1
                save("continued")
        if n != 1 or src:
            return
        options = end_options(hand, own)
        best = max(v[0] for v in options.values())
        actual = options[-1 if discard else card][0]
        if best > 0:
            s["positive"] += 1
            s["best"] += actual == best
            for i, kind in enumerate(("bonus_flip", "mult_flip"), 1):
                if flips(options, i):
                    s[kind] += 1
                    s[kind + "_best"] += actual == best
                    save(kind + ("_hit" if actual == best else "_miss"))
        if r == 3:
            lead = carry + sum(map(score, own)) - sum(map(score, opp))
            if lead + best > 0:
                s["can_win_now"] += 1
                if lead + actual <= 0:
                    s["threw"] += 1
                    save("threw")

    for g in range(len(data["seats"])):
        initial.clear()
        races.clear()
        rounds, _ = replay(data, g, observer=observe)
        # Each reference points to the completed expedition of the original round.
        for s, tier, col in initial:
            wagers = sum(rank(x) == 0 for x in col)
            s[tier + "_opened"] += bool(col)
            s[tier + "_invested"] += wagers > 0
            s[tier + "_double"] += wagers >= 2
            s[tier + "_score"] += score(col)
            s[tier + "_red"] += score(col) < 0
        for (_, _, _, length), (s, tag, col, n) in races.items():
            s[tag + "_done"] += len(col) > length
            if n <= 4:
                s[tag + "_late_done"] += len(col) > length
        for i, row in enumerate(rounds):
            counters[i % 2].update(row)
    return [
        dict(run=name, side=side, games=len(data["seats"]), **s)
        for side, s in zip(("F", name.split("-")[0]), counters, strict=True)
    ], list(examples.values())


def main(folder, paths):
    jobs = zip(("card-f1", "card-f2", "v5-f1", "v5-f2"), paths, strict=True)
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(review, jobs))
    rows = [row for pair, _ in results for row in pair]
    keys = sorted(set().union(*rows) - {"run", "side", "games"})
    write(
        folder / "moves.csv",
        [
            dict(run=r["run"], side=r["side"], games=r["games"], **{k: r.get(k, 0) for k in keys})
            for r in rows
        ],
    )
    write(folder / "examples.csv", [row for _, samples in results for row in samples])


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
