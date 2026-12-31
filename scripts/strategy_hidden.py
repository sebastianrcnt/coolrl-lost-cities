"""Paired final-round decisions whose answer depends on unseen cards.

Two views share the hand, legal moves, both boards, every pile top, known
opposing cards and turn. A few buried discards trade places with unseen cards.
switch pairs reverse the answer (draw stock now or prolong with a pile draw).
stay pairs change the same number of cards without reversing it. Definitions,
grades and stopping rules were fixed in docs/plans/hidden-pairs.md.

  propose  constructed deals only, count grades (no bank written)
  natural  V4 self-play positions and all same-color swaps
  build    freeze a dev or test bank
  infer / score / compare  policies on a frozen bank
"""

import argparse
import csv
import json
from collections import Counter
from itertools import chain, permutations, product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from scripts.strategy_hidden_exact import (
    acceptable,
    best1,
    columns,
    judge,
    parse,
    play,
    solve,
    tilt,
)
from scripts.strategy_hidden_exact import kind as direction

GRADES = ("A", "B")
RELATIONS = ("switch", "stay")
SWAPS = dict(A=3, B=1)
SPLITS = dict(dev=(73301, 2), test=(73401, 8))
MIN_GAP = 1.0
TILTS = 2.0 ** (np.arange(-6, 7) / 2)


def useful(cols, card):
    p = play(cols, card)
    return p is not None and p[0] > 0


def deal(a, b, k, rng):
    """One random legal deal and its counterpart with k swapped cards, or None.

    My expedition a and theirs in b are open. Everything else is random. Side 0
    leaves k more cards the opponent can score unseen. Side 1 buries them.
    """
    others = [c for c in range(5) if c not in (a, b)]
    rng.shuffle(others)

    def column(c, top, bets):
        count = int(rng.integers(1, 4))
        ranks = rng.choice(np.arange(2, top + 1), min(count, top - 1), replace=False)
        return [12 * c + i for i in range(bets)] + sorted(12 * c + int(r) + 1 for r in ranks)

    mine = column(a, int(rng.integers(2, 6)), int(rng.choice(3, p=[0.6, 0.3, 0.1])))
    theirs = column(b, int(rng.integers(2, 6)), int(rng.choice(3, p=[0.6, 0.3, 0.1])))
    if rng.random() < 0.5:
        mine += column(others[0], int(rng.integers(3, 9)), 0)
    if rng.random() < 0.5:
        theirs += column(others[1], int(rng.integers(3, 9)), 0)
    me, them = columns(mine), columns(theirs)
    free = [x for x in range(60) if x not in mine + theirs]
    live = [x for x in free if useful(me, x) and not useful(them, x)]
    dead = [x for x in free if not useful(me, x) and not useful(them, x)]
    keys = int(rng.integers(2, 4))
    if len(live) < keys or len(dead) < 8 - keys:
        return None
    hand = [*rng.choice(live, keys, replace=False), *rng.choice(dead, 8 - keys, replace=False)]
    hand = list(map(int, hand))
    rest = [x for x in free if x not in hand]
    good = [x for x in rest if useful(them, x)]
    bad = [x for x in rest if not useful(them, x)]
    n = int(rng.integers(k, 9))
    if len(good) < n or len(bad) < 10 - n + k:
        return None
    rng.shuffle(good)
    rng.shuffle(bad)
    # Usually keep my remaining scoring cards out of the piles and end each pile
    # with a card neither side can use. This only shapes proposals. The solver
    # still decides every label.
    focused = rng.random() < 0.85
    if focused:
        bad.sort(key=lambda x: not useful(me, x))
    unseen = good[:n] + bad[: 10 - n]
    thrown = good[n:] + bad[10 - n :]
    rng.shuffle(unseen)
    rng.shuffle(thrown)
    if focused:
        cover = {x // 12: x for x in thrown if not useful(me, x) and not useful(them, x)}
        thrown = [x for x in thrown if x not in cover.values()] + list(cover.values())
    out = [x for x in unseen if x in good]
    if rng.random() < 0.5:  # Highest cards first, or an arbitrary subset.
        out.sort(key=lambda x: -play(them, x)[0])
    out = out[:k]
    into = [x for x in thrown if x in bad and (not focused or x not in cover.values())]
    rng.shuffle(into)
    sides = []
    for swap in ({}, dict(chain(zip(out, into), zip(into, out)))):
        line = [swap.get(x, x) for x in thrown]
        hidden = [swap.get(x, x) for x in unseen]
        # Discards follow all plays. Hand them out in the order they will be made.
        times = [2 * i for i in range(len(mine), 21)]
        times = sorted(times + [2 * i + 1 for i in range(len(theirs), 21)])
        turns = list(zip(times, line, strict=True))
        placed = mine + [x for t, x in turns if t % 2 == 0]
        replies = theirs + [x for t, x in turns if t % 2]
        queue = [*placed, *hand], [*replies, *hidden[:8]]
        deck = queue[0][:8] + queue[1][:8]
        deck += chain.from_iterable(zip(queue[0][8:], queue[1][8:], strict=True))
        deck += hidden[8:]
        moves = [0] * 42
        moves[::2] = _oldest(queue[0], len(mine))
        moves[1::2] = _oldest(queue[1], len(theirs))
        sides.append((deck, moves, _loc(mine, theirs, hand, _piles(queue, mine, theirs), hidden)))
    first, second = (x[2] for x in sides)
    changed = np.flatnonzero(first != second)
    if len(changed) != 2 * k or not np.isin([first[changed], second[changed]], (4, 6)).all():
        return None  # A pile top changed.
    return sides


def _oldest(queue, plays):
    """Always place the oldest card and draw stock."""
    return [12 * sum(x < queue[i] for x in queue[i : i + 8]) + 6 * (i >= plays) for i in range(21)]


def _piles(queue, mine, theirs):
    piles = [[] for _ in range(5)]
    for i in range(21):
        for cards, n in zip(queue, (len(mine), len(theirs)), strict=True):
            if i >= n:
                piles[cards[i] // 12].append(cards[i])
    return piles


def _loc(mine, theirs, hand, piles, unseen):
    loc = np.full(60, -1)
    loc[hand], loc[mine], loc[theirs], loc[unseen] = 0, 1, 2, 6
    for p in piles:
        loc[p] = 4
        if p:
            loc[p[-1]] = 3
    if (loc < 0).any():
        raise ValueError("Lost a card")
    return loc


def gap(values, good):
    """A lower bound on best minus runner-up, averaged over uniform hands."""
    low, high = values.low.mean(1), values.high.mean(1)
    return float(low[good].max() - (high[~good].max() if (~good).any() else -np.inf))


def relation(kinds, good):
    """switch, stay or None if undecided or without a common answer."""
    if "open" in kinds:
        return None
    if kinds[0] != kinds[1]:
        return "switch"
    return "stay" if (good[0] & good[1]).any() else None


def label(pair, values=None):
    """Grade a pair of location vectors by the strictest applicable claim."""
    values = values or [solve(x) for x in pair]
    notes = [judge(v) for v in values]
    actions = values[0].actions
    if not np.array_equal(actions, values[1].actions):
        raise ValueError("Legal moves differ")
    found = {}
    for grade in ("A", "B", "C"):
        good = [n["good"][grade] for n in notes]
        kinds = [n["kind"][grade] for n in notes]
        found[grade] = relation(kinds, good)
    grade = next((g for g in GRADES if found[g]), None)
    record = dict(relations=found, grade=grade)
    if grade is None:
        return record
    good = [n["good"][grade] for n in notes]
    kinds = [n["kind"][grade] for n in notes]
    if found[grade] == "switch" and (good[0] & good[1]).any():
        raise ValueError("Answer sets overlap")
    blank = [judge(solve(x, expose=False))["kind"][grade] for x in pair]
    robust = np.ones(len(TILTS), bool)
    for v, kind in zip(values, kinds, strict=True):
        robust &= [direction(v, acceptable(v.low, v.high, tilt(v, t))) == kind for t in TILTS]
    low, high = (np.stack([getattr(v, f).mean(1) for v in values]) for f in ("low", "high"))
    best = [x[g].max() for x, g in zip(low, good, strict=True)]
    menu = np.zeros(len(actions), bool)
    stock = actions % 6 == 0
    for v in values:
        for part in (stock, ~stock):
            idx = np.flatnonzero(part)
            if grade == "A":
                bad = (v.low[idx][:, None] > v.high[idx][None]).all(2).any(0)
            else:
                bad = v.high[idx].mean(1) < v.low[idx].mean(1).max() - 1e-9
            menu[idx[~bad]] = True
    record.update(
        relation=found[grade],
        kinds=kinds,
        good=np.stack([_wide(actions, g) for g in good]),
        menu=_wide(actions, menu),
        gap=[gap(v, g) for v, g in zip(values, good, strict=True)],
        blind_loss=max(0.0, float(np.mean(best) - high.mean(0).max())),
        pure=blank == kinds,
        robust=robust,
        mixed=[min(n["stop_share"], n["extend_share"]) > 0 for n in notes],
        shares=[(n["stop_share"], n["extend_share"]) for n in notes],
        useful=[float(v.useful.mean()) for v in values],
    )
    return record


def _wide(actions, flags):
    out = np.zeros(96, bool)
    out[actions[flags]] = True
    return out


def eligible(record, grade):
    return record["grade"] == grade and record["pure"] and min(record["gap"]) >= MIN_GAP


def _slot(name, kinds):
    return name if name == "switch" else "stay_" + kinds[0]


def _screen(pair, grade, slots, rng):
    """Skip deals that cannot be used. Never decides an answer.

    An action that survives on a few hands also survives on all of them, so an
    undecided sample means an undecided grade A view.
    """

    def usable(notes):
        kinds = [n["kind"][grade] for n in notes]
        if "open" in kinds:
            return False
        if len(kinds) == 1:
            return True
        name = _slot("switch" if kinds[0] != kinds[1] else "stay", kinds)
        return name in slots

    if grade == "A":
        some = []
        for loc in pair:
            unseen = np.flatnonzero(loc == 6)
            hands = [tuple(sorted(rng.permutation(unseen)[:8].tolist())) for _ in range(5)]
            some.append(judge(solve(loc, hands=hands)))
        if not usable(some):
            return False
    values = [solve(pair[0])]
    if not usable([judge(values[0])]):
        return False
    values.append(solve(pair[1]))
    return values if usable([judge(v) for v in values]) else False


def _fill(job):
    """Collect variants of switch and stay pairs for one grade and color pair."""
    seed, grade, a, b, variants, limit = job
    rng = np.random.default_rng(seed)
    want = {"switch": variants, "stay_stop": variants // 2, "stay_extend": variants // 2}
    found = {k: [] for k in want}
    stats = Counter()
    census = variants >= limit

    def open_slots():
        return [k for k, n in want.items() if len(found[k]) < n]

    for _ in range(limit):
        if all(len(found[k]) >= n for k, n in want.items()):
            break
        sides = deal(a, b, SWAPS[grade], rng)
        if sides is None:
            continue
        stats["deals"] += 1
        values = None if census else _screen([s[2] for s in sides], grade, open_slots(), rng)
        if values is False:
            continue
        record = label([s[2] for s in sides], values)
        for g, r in record["relations"].items():
            stats[f"{g}_{r or 'undecided'}"] += 1
        if not eligible(record, grade):
            continue
        slot = _slot(record["relation"], record["kinds"])
        stats["eligible_" + slot] += 1
        if len(found[slot]) < want[slot]:
            if rng.random() < 0.5:  # Do not let the row order reveal the side.
                sides = sides[::-1]
                for key in ("kinds", "gap", "mixed", "shares", "useful"):
                    record[key] = record[key][::-1]
                record["good"] = record["good"][::-1]
            found[slot].append((sides, record))
    return (grade, a, b), found, stats


def fill(split, workers, variants=None, limit=20000):
    seed, size = SPLITS[split]
    size = variants or size
    colors = list(permutations(range(5), 2))
    jobs = [
        ((seed, i), g, a, b, size, limit) for i, (g, (a, b)) in enumerate(product(GRADES, colors))
    ]
    with get_context("spawn").Pool(workers) as pool:
        return pool.map(_fill, jobs, chunksize=1)


def replay(decks, moves):
    """Two scoreless rounds, then the third from its deal, checked move by move."""
    import jax

    import scripts.strategy_data  # noqa: F401  Load its constants outside the trace.
    from scripts.strategy_interventions import _replay_batch

    n = len(decks)
    plain = np.tile(np.arange(60), (n, 2, 1))
    full = np.concatenate([plain, np.asarray(decks)[:, None]], 1)
    moves = np.concatenate([np.full((n, 88), 6), np.asarray(moves)], 1)
    rows, valid = jax.jit(_replay_batch)(full, np.zeros((n, 3), int), moves)
    if not valid:
        raise ValueError("Illegal move from the deal")
    return {k: np.asarray(v) for k, v in rows.items()}


SAME = ("hand", "mask", "discard", "margin", "carry", "step", "deck_remaining", "round")
BOARD = ("top", "length", "wagers", "sum")


def check_views(rows, locs):
    """Replayed views match the solver inputs, and pairs differ only where allowed."""
    np.testing.assert_array_equal(rows["loc"], locs)
    if not ((rows["deck_remaining"] == 2) & (rows["round"] == 2) & (rows["step"] < 390)).all():
        raise ValueError("Wrong phase")
    for key in (*SAME, *BOARD, *("opp_" + k for k in BOARD)):
        np.testing.assert_array_equal(rows[key][::2], rows[key][1::2], err_msg=key)
    x, y = rows["loc"][::2], rows["loc"][1::2]
    diff = x != y
    if not (np.isin(x[diff], (4, 6)) & np.isin(y[diff], (4, 6))).all():
        raise ValueError("A visible card differs")
    if not diff.any(1).all():
        raise ValueError("Identical pair")
    # Only card channels and unseen/buried point totals may move in the actor input.
    moved = np.flatnonzero((rows["obs"][::2] != rows["obs"][1::2]).any(0))
    allowed = set(np.flatnonzero(np.isin(np.arange(420) % 7, (4, 6)))) | set(range(471, 501))
    if not set(moved) <= allowed:
        raise ValueError(f"Unexpected observation fields {sorted(set(moved) - allowed)}")


def build(folder, split, workers):
    from scripts.strategy_bench import save

    results = fill(split, workers)
    entries, stats = [], Counter()
    for (grade, a, b), found, count in results:
        stats.update({f"{grade}.{k}": v for k, v in count.items()})
        for slot, items in found.items():
            entries += [(grade, a, b, slot, *item) for item in items]
    sizes = Counter((e[0], e[3]) for e in entries)
    print(sizes, dict(stats))
    size = SPLITS[split][1]
    for grade in GRADES:
        for slot, n in (("switch", size), ("stay_stop", size // 2), ("stay_extend", size // 2)):
            if sizes[grade, slot] != 20 * n:
                raise ValueError(f"Incomplete bank: {grade} {slot} {sizes[grade, slot]}")
    decks, moves, locs = (np.array([side[i] for e in entries for side in e[4]]) for i in range(3))
    rows = replay(decks, moves)
    check_views(rows, locs)
    if len(np.unique(rows["obs"], axis=0)) != len(locs):
        raise ValueError("Repeated view")
    records = [e[5] for e in entries]
    key = dict(
        grade=np.array([e[0] for e in entries]),
        slot=np.array([e[3] for e in entries]),
        colors=np.array([e[1:3] for e in entries]),
        kinds=np.array([r["kinds"] for r in records]),
        good=np.stack([r["good"] for r in records]),
        menu=np.stack([r["menu"] for r in records]),
        gap=np.array([r["gap"] for r in records]),
        blind_loss=np.array([r["blind_loss"] for r in records]),
        robust=np.stack([r["robust"] for r in records]),
        mixed=np.array([r["mixed"] for r in records]),
        shares=np.array([r["shares"] for r in records]),
        useful=np.array([r["useful"] for r in records]),
        decks=decks,
        moves=moves,
    )
    # The free question, then the same view with a two-way menu.
    menu = np.repeat(key["menu"], 2, axis=0)
    if (menu & ~rows["mask"]).any():
        raise ValueError("Illegal menu entry")
    inputs = {k: np.concatenate([rows[k]] * 2) for k in ("obs", "carry")}
    inputs["mask"] = np.concatenate([rows["mask"], menu])
    order = np.random.default_rng(SPLITS[split][0] + 1).permutation(len(menu) * 2)
    key["inverse"] = np.argsort(order)
    obs = rows.pop("obs")
    del obs
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        version="lc-hidden-v1",
        split=split,
        pairs=len(entries),
        inputs=save(folder / "inputs.npz", {k: v[order] for k, v in inputs.items()}),
        positions=save(folder / "positions.npz", rows),
        key=save(folder / "key.npz", key),
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (folder / "search.json").write_text(json.dumps(dict(sorted(stats.items())), indent=2) + "\n")
    print(manifest)


def _scan(loc):
    """Grade a natural view and every same-color swap of an unseen and buried card."""
    _, _, them, _, _, unseen = parse(loc)
    base = solve(loc)
    note = judge(base)
    swaps = []
    for x in unseen:
        for y in np.flatnonzero(loc == 4):
            if x // 12 != y // 12 or useful(them, x) == useful(them, int(y)):
                continue
            other = loc.copy()
            other[[x, y]] = other[[y, x]]
            swaps.append((x, int(y), label([loc, other], [base, solve(other)])))
    return note, swaps


def natural(folder, matches, seed, workers):
    """Prevalence among V4 games. Found switches are replayed from the first deal."""
    import jax

    from lost_cities_jax.match_eval import match_bank
    from scripts.strategy_data import collect
    from scripts.strategy_interventions import _prefix, _replay_batch

    data = collect(matches, seed)
    rows = np.flatnonzero(
        (data["round"] == 2) & (data["deck_remaining"] == 2) & (data["step"] < 390)
    )
    with get_context("spawn").Pool(workers) as pool:
        notes = pool.map(_scan, list(data["loc"][rows]), chunksize=8)
    table = Counter()
    pairs = []
    for i, (note, swaps) in zip(rows, notes, strict=True):
        for g in ("A", "B", "C"):
            table["positions", g, note["kind"][g]] += 1
        table["positions", "mixed", min(note["stop_share"], note["extend_share"]) > 0] += 1
        for g in ("A", "B", "C"):
            rel = [s[2]["relations"][g] for s in swaps]
            table["swaps", g, "all"] += len(rel)
            table["swaps", g, "switch"] += rel.count("switch")
            table["swaps", g, "stay"] += rel.count("stay")
            table["positions with a switch", g, "switch" in rel] += 1
        for x, y, r in swaps:
            if r["grade"]:
                good = r["relation"] == "switch" and r["pure"]
                table["pure switch, gap >= 1", r["grade"], good and min(r["gap"]) >= MIN_GAP] += 1
            if r["grade"] and r["relation"] == "switch":
                pairs.append((int(i), x, y, r))
    out = [dict(scope=a, grade=b, outcome=str(c), count=n) for (a, b, c), n in table.items()]
    out.append(dict(scope="games", grade="", outcome="", count=matches))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "natural.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, out[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)
    if not pairs:
        return
    orders = tuple(map(np.asarray, match_bank(seed, matches)))
    starts = np.unique(data["game"], return_index=True)[1]
    decks, coins, paths, locs = [], [], [], []
    for i, x, y, _ in pairs:
        for old, new in ((x, x), (x, y)):
            deck = orders[0][data["game"][i]].astype(int)
            swap = np.arange(60)
            swap[[old, new]] = new, old
            deck[2] = swap[deck[2]]
            decks.append(deck)
            coins.append(orders[1][data["game"][i]])
            paths.append(_prefix(data, i, i - data["step"][i], old, new, starts))
            loc = data["loc"][i].copy()
            loc[[old, new]] = loc[[new, old]]
            locs.append(loc)
    moves = np.full((len(paths), max(map(len, paths))), -1)
    for m, p in zip(moves, paths, strict=True):
        m[: len(p)] = p
    seen, valid = jax.jit(_replay_batch)(np.array(decks), np.array(coins), moves)
    if not valid:
        raise ValueError("Illegal natural counterpart")
    seen = {k: np.asarray(v) for k, v in seen.items()}
    check_views(seen, np.array(locs))
    np.savez_compressed(
        folder / "natural.npz",
        loc=np.array(locs),
        mask=seen["mask"],
        obs=seen["obs"],
        carry=seen["carry"],
        action=seen["action"],
        grade=np.array([p[3]["grade"] for p in pairs]),
        kinds=np.array([p[3]["kinds"] for p in pairs]),
        good=np.stack([p[3]["good"] for p in pairs]),
        gap=np.array([p[3]["gap"] for p in pairs]),
        pure=np.array([p[3]["pure"] for p in pairs]),
        row=np.array([p[0] for p in pairs]),
        game=data["game"][[p[0] for p in pairs]],
    )
    print("replayed natural switches:", len(pairs))


def propose(workers, limit):
    """Counts only, for deciding whether a bank is feasible."""
    total = Counter()
    for (grade, _, _), found, stats in fill("dev", workers, variants=10**6, limit=limit):
        total.update({f"{grade}.{k}": v for k, v in stats.items()})
    print(json.dumps(dict(sorted(total.items())), indent=2))


def control(rows, key, name):
    """Reference policies. solver reads the key, the others only the public view.

    blind assumes the unseen hand scores nothing. always_stop takes the best
    points and draws stock. countN stops if N unseen cards can score for the
    opponent and otherwise plays blind.
    """
    good = key["good"].reshape(-1, 96)
    if name == "solver":
        pick = good.argmax(1)
    elif name == "v4":
        pick = rows["action"]
    else:
        pick = np.zeros(len(good), int)
        for i, loc in enumerate(rows["loc"]):
            hand, mine, theirs, piles, _, unseen = parse(loc)
            threats = sum(useful(theirs, x) for x in unseen)
            stop = name == "always_stop" or (
                name.startswith("count") and threats >= int(name.removeprefix("count"))
            )
            scores = {}
            for a in map(int, np.flatnonzero(rows["mask"][i])):
                slot, move = divmod(a, 12)
                gain, cols = (0, mine) if move >= 6 else play(mine, hand[slot])
                if move % 6:
                    if stop:
                        continue
                    rest = hand[:slot] + hand[slot + 1 :]
                    top = piles[move % 6 - 1][-1]
                    gain += best1(cols, tuple(sorted((*rest, top))))
                scores[a] = gain
            pick[i] = max(scores, key=lambda a: (scores[a], -a))
    return np.eye(96)[np.concatenate([pick, pick])]


def grade(prob, key, mask):
    """Both members must be right. A stay pair counts the same way."""
    n = len(key["grade"])
    free, menu = prob[: 2 * n].reshape(n, 2, 96), prob[2 * n :].reshape(n, 2, 96)
    good, stop = key["good"], key["kinds"] == "stop"
    pick, choice = free.argmax(2), menu.argmax(2)
    hit = np.take_along_axis(good, pick[..., None], 2)[..., 0]
    menu_hit = np.take_along_axis(good, choice[..., None], 2)[..., 0]
    way = (pick % 6 == 0) == stop
    mass = (free * good).sum(2)
    end = free[:, :, ::6].sum(2)
    legal = mask[: 2 * n].reshape(n, 2, 96)
    chance = (good & legal).sum(2) / legal.sum(2)
    result = {}
    for g in GRADES:
        for name in ("switch", "stay", "stay_stop", "stay_extend"):
            idx = (key["grade"] == g) & np.char.startswith(key["slot"], name)
            result[f"{g}_{name}"] = dict(
                pairs=int(idx.sum()),
                top1_hits=int(hit[idx].all(1).sum()),
                view_hits=int(hit[idx].sum()),
                direction_hits=int(way[idx].all(1).sum()),
                menu_hits=int(menu_hit[idx].all(1).sum()),
                changed_direction=int(((pick[idx] % 6 == 0) @ [1, -1] != 0).sum()),
                sampled=float(mass[idx].prod(1).mean()),
                uniform=float(chance[idx].prod(1).mean()),
                stop_probability=float(end[idx].mean()),
            )
        idx = (key["grade"] == g) & (key["slot"] == "switch")
        sign = np.where(stop[idx], 1, -1)
        shift = (end[idx] * sign).sum(1)
        result[f"{g}_switch"]["stop_shift"] = float(shift.mean())
        result[f"{g}_switch"]["stop_shift_se"] = float(shift.std(ddof=1) / idx.sum() ** 0.5)
    return result


def score(folder, model, checkpoint):
    from scripts.strategy_bench import digest, infer, read, validate

    manifest = json.loads((folder / "manifest.json").read_text())
    frozen = Path(__file__).resolve().parents[1] / "configs" / "hidden-v1"
    if manifest != json.loads((frozen / f"{manifest['split']}.json").read_text()):
        raise ValueError("Not the frozen bank")
    inputs = read(folder / "inputs.npz", manifest["inputs"])
    key = read(folder / "key.npz", manifest["key"])
    inverse = key.pop("inverse")
    if checkpoint is None and model != "uniform":
        rows = read(folder / "positions.npz", manifest["positions"])
        prob, identity = control(rows, key, model), model
    else:
        prob, identity = infer(inputs, checkpoint)
        validate(prob, inputs["mask"])
        prob = prob[inverse]
    report = dict(
        model=model,
        identity=identity,
        bank=manifest,
        predictions=digest({"prob": prob}),
        results=grade(prob, key, inputs["mask"][inverse]),
    )
    (folder / f"report-{model}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(model, json.dumps({k: v["top1_hits"] for k, v in report["results"].items()}))


def compare(folder):
    reports = [json.loads(p.read_text()) for p in sorted(folder.glob("report-*.json"))]
    with (folder / "results.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "identity", "set", "metric", "value"])
        for r in reports:
            for name, metrics in r["results"].items():
                for metric, value in metrics.items():
                    if r["model"] == "uniform" and "hits" in metric:
                        continue  # Every action ties.
                    w.writerow([r["model"], r["identity"], name, metric, value])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices="propose natural build score compare".split())
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/hidden-pairs"))
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--matches", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=73501)
    parser.add_argument("--model", default="uniform")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    folder = args.root / args.split
    if args.command == "propose":
        propose(args.workers, args.limit)
    elif args.command == "natural":
        natural(args.root / "natural", args.matches, args.seed, args.workers)
    elif args.command == "build":
        build(folder, args.split, args.workers)
    elif args.command == "score":
        score(folder, args.model, args.checkpoint)
    else:
        compare(folder)


if __name__ == "__main__":
    main()
