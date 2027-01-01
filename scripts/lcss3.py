# ruff: noqa: E501
"""LCSS v2.1 (planned as v3): multiple-choice questions whose answers no player decided.

    python -m scripts.lcss3 build dev SETS   runs/tmp/lcss-v3/dev.json
    python -m scripts.lcss3 exam human       questions.json of the web exam
    python -m scripts.lcss3 sheet dev        the same questions as text without answers

Positions are built card by card. A rule player, network, search or playout is used nowhere.
Proved forms (P) check for every position that what the answer guarantees beats the most that any
other option can guarantee. Principle forms (R) check the public conditions of the principle.
Definitions: docs/plans/lcss-v3.md.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from scripts import lcss as L
from scripts.lcss import NAMES, H, M, P, Pos, R, U, gain, points, rank

OUT = Path(__file__).resolve().parents[1] / "runs" / "tmp" / "lcss-v3"
BANKS = Path(__file__).resolve().parents[1] / "configs" / "lcss-v2.1"
VERSION = "lcss-v2.1"
SEEDS = {"dev": 91101, "test": 91202, "human": 91303}


def card(suit, r):
    """The number r of a color, or its wager 0, 1 or 2 as (suit, -1), (suit, -2), (suit, -3)."""
    return 12 * suit + (r + 1 if r > 0 else -1 - r)


def dead(pos, c, who):
    top = pos.top(who, c // 12)
    return rank(c) < top if rank(c) else top > 0


def useless(pos, c):
    return dead(pos, c, M) and dead(pos, c, R)


def most(pos, suit, who=M, hidden=(), least=0):
    """The best final score of a color after ``least`` or more further cards, from every card that is
    on no board and without a turn limit."""
    mine = pos.cards(who, suit)
    left = [
        c
        for c in range(12 * suit, 12 * suit + 12)
        if pos.loc[c] not in (M, R) and c not in hidden and not dead(pos, c, who)
    ]
    return max(
        points(sorted([*mine, *extra]))
        for k in range(least, len(left) + 1)
        for extra in itertools.combinations(left, k)
    )


def rival_most(pos):
    """What the rival can still add to open colors. With two turns left a new color cannot pay."""
    mine = pos.cards(H)
    return sum(most(pos, s, R, mine) - points(pos.cards(R, s)) for s in range(5) if pos.cards(R, s))


def next_gain(pos, where):
    """The best single placement with cards from these places."""
    found = [gain(pos, c) for w in where for c in pos.cards(w) if pos.playable(c)]
    return max([0, *found])


def compose(rng, deck, keys, closed=(), tops=(), busy=0.75, filler=None):
    """A random legal position around fixed cards. ``closed`` colors hold nothing but keys."""
    loc = np.zeros(60, int)
    for c, w in keys.items():
        loc[c] = w
    table = 44 - deck
    room = {M: table // 2 - (loc == M).sum(), R: (table + 1) // 2 - (loc == R).sum()}
    for who in (M, R):
        for s in rng.permutation(5):
            if s in closed or rng.random() > busy:
                continue
            free = [c for c in range(12 * s, 12 * s + 12) if loc[c] == U and c not in keys]
            n = min(len(free), room[who], int(rng.integers(1, 3 + table // 8)))
            for c in rng.choice(free, max(n, 0), replace=False) if free else ():
                loc[c] = who
                room[who] -= 1
    need = table - (loc >= M).sum()
    spare = [c for c in range(60) if loc[c] == U and c not in keys and c // 12 not in closed]
    if need < 0 or need > len(spare):
        return None
    loc[rng.choice(spare, need, replace=False)] = P
    piles = [[int(c) for c in rng.permutation(np.flatnonzero(loc == P)) if c // 12 == s]
             for s in range(5)]  # fmt: skip
    for c in tops:
        piles[c // 12].remove(c)
        piles[c // 12].append(c)
    p = Pos(loc, piles)
    filler = filler or (lambda p, c: not p.playable(c))
    pool = [c for c in p.cards(U) if c not in keys and c // 12 not in closed and filler(p, c)]
    need = 8 - len(p.cards(H))
    if need < 0 or need > len(pool):
        return None
    for c in rng.choice(pool, need, replace=False) if need else ():
        p.loc[c] = H
    return p if p.valid() else None


def best_gain(pos, menu):
    """Deck draws with one or two cards left: the largest immediate gain, by at least two points."""
    values = [gain(pos, c, play) for c, play, _ in menu]
    order = np.argsort(values)
    return int(order[-1]) if values[order[-1]] - values[order[-2]] >= 2 else None


def certify(lows, highs):
    """The option whose guarantee beats the cap of every other one."""
    for k, low in enumerate(lows):
        if all(low > high for j, high in enumerate(highs) if j != k):
            return k
    return None


# Each form returns (first view, second view, menu, two answers, short reasons) or None.


def pairs(rng, low=2, gap=1):
    a = int(rng.integers(low, 11 - gap))
    return a, int(rng.integers(a + gap, 11))


def junk(pos, rng, taken=()):
    found = [c for c in pos.cards(H) if useless(pos, c) and c not in taken]
    return int(rng.choice(found)) if found else None


def fewer(pos, rng, keep):
    """One card less in the deck: an unseen card that is useless to both goes under its pile."""
    pool = [c for c in pos.cards(U) if useless(pos, c) and c not in keep and pos.piles[c // 12]]
    if not pool:
        return None
    q = pos.copy()
    q.move(int(rng.choice(pool)), P)
    return q if q.valid() else None


def endgame(rng, deck):
    """My open color with two cards to play. Most other colors are over for both players."""
    s, free, *over = (int(x) for x in rng.permutation(5))
    a, b = pairs(rng, 3)
    bets = int(rng.integers(0, 3))
    keys = {card(s, a): H, card(s, b): H, card(s, int(rng.integers(2, a))): M, card(free, 10): R}
    keys |= {card(s, -1 - i): M for i in range(bets)}
    for suit in over:
        who = (M, R) if rng.random() < 0.5 else (R, M)
        keys |= {card(suit, 10): who[0], card(suit, int(rng.integers(8, 10))): who[1]}
    p = compose(rng, deck, keys, busy=0.95, filler=lambda p, c: True)
    if p is None or p.top(M, s) >= a or len(p.cards(M, s)) > 5:
        return None
    if any(p.cards(R, i) and p.top(R, i) < 2 for i in range(5)):
        return None
    return p, card(s, a), card(s, b)


def low_then_high(rng):
    """Deck 3: both cards fit, the low one first. Deck 2: only one fits, the high one."""
    made = endgame(rng, 3)
    if not made:
        return None
    p, a, b = made
    d = junk(p, rng)
    q = d is not None and fewer(p, rng, (a, b, d))
    others = [c for c in p.cards(H) if c // 12 != a // 12 and p.playable(c) and gain(p, c) < 0]
    if not q or not others:
        return None
    menu = [(a, True, 0), (b, True, 0), (d, False, 0), (int(rng.choice(others)), True, 0)]
    caps = []
    for c, play, _ in menu:
        after = p.copy()
        after.move(c, M if play else P)
        caps.append(gain(p, c, play) + next_gain(after, (H, U, P)))
    after = p.copy()
    after.move(a, M)
    floor = gain(p, a) + gain(after, b) - rival_most(p)
    first = 0 if all(floor > x for x in caps[1:]) else None
    return p, q, menu, (first, best_gain(q, menu)), ("low", "high")


def stretch(rng):
    """Deck 2: play low and draw a pile to get another turn. Deck 1: play high and end."""
    made = endgame(rng, 2)
    if not made:
        return None
    p, a, b = made
    d = junk(p, rng)
    q = d is not None and fewer(p, rng, (a, b, d))
    if not q:
        return None
    piles = [s for s in range(5) if s != d // 12 and p.piles[s] and q.piles[s]
             and useless(p, p.piles[s][-1])]  # fmt: skip
    if not piles:
        return None
    s = int(rng.choice(piles))
    menu = [(a, True, s + 1), (b, True, 0), (a, True, 0), (d, False, 0)]
    after = p.copy()
    after.move(a, M)
    low = gain(p, a) + gain(after, b) - rival_most(p)
    first = 0 if low > max(gain(p, b), gain(p, a), 0) else None
    return p, q, menu, (first, 1 if gain(q, b) > gain(q, a) > 0 else None), ("stretch", "end")


def fetch(rng):
    """Deck 2: take the card that fits, there is a turn to play it. Deck 1: there is none."""
    s = int(rng.integers(5))
    z = int(rng.integers(4, 11))
    keys = {card(s, z): P, card(s, int(rng.integers(2, z))): M}
    p = compose(rng, 2, keys, tops=[card(s, z)], busy=0.95)
    if p is None or not p.playable(card(s, z)) or next_gain(p, (H,)) > 0:
        return None
    if any(p.cards(R, i) and p.top(R, i) < 2 for i in range(5)):
        return None
    d = junk(p, rng)
    q = d is not None and fewer(p, rng, (d,))
    others = [i for i in range(5) if i not in (s, d and d // 12) and p.piles[i]
              and useless(p, p.piles[i][-1])] if q else []  # fmt: skip
    if len(others) < 2 or d // 12 == s:
        return None
    x, y = (int(i) for i in rng.choice(others, 2, replace=False))
    menu = [(d, False, s + 1), (d, False, 0), (d, False, x + 1), (d, False, y + 1)]
    # Without another turn a pile draw only gives the rival a last one, which must be worth something.
    first = 0 if gain(p, card(s, z)) > rival_most(p) + 1 else None
    return p, q, menu, (first, 1 if rival_most(q) > 0 else None), ("fetch", "no_turn")


def mirror(rng, deck, build, closed):
    """Two colors with the same outside. The second view exchanges what belongs to them."""
    a, b = (int(x) for x in rng.choice(5, 2, replace=False))
    p = compose(rng, deck, build(a, b), closed=(a, b) if closed else (), busy=0.8)
    if p is None:
        return None
    q = Pos(p.loc, p.piles)
    x, y = p.loc[12 * a : 12 * a + 12].copy(), p.loc[12 * b : 12 * b + 12].copy()
    q.loc[12 * a : 12 * a + 12], q.loc[12 * b : 12 * b + 12] = y, x
    return (a, b, p, q) if q.valid() else None


def calm(pos, menu):
    """Nothing urgent outside the options."""
    cards = {m[0] for m in menu}
    for c in pos.cards(H):
        if c not in cards and pos.playable(c) and gain(pos, c) >= 8:
            return False
    for pile in pos.piles:
        if pile and not (dead(pos, pile[-1], M) or not pos.cards(M, pile[-1] // 12)):
            return False
        if pile and pos.cards(R, pile[-1] // 12) and not dead(pos, pile[-1], R):
            return False
    return True


def open_small(rng):
    """Early: two closed colors with the same two cards, and two higher ones in one of them."""
    lo, hi = int(rng.integers(2, 5)), int(rng.integers(6, 8))
    top = sorted(int(x) for x in rng.choice(np.arange(hi + 1, 11), 2, replace=False))
    if hi - lo < 3 or lo + hi + sum(top) < 26:
        return None
    made = mirror(rng, int(rng.integers(30, 40)), lambda a, b: {
        card(a, lo): H, card(a, hi): H, card(b, lo): H, card(b, hi): H,
        card(a, top[0]): H, card(a, top[1]): H}, True)  # fmt: skip
    if not made:
        return None
    a, b, p, q = made
    menu = [(card(s, r), True, 0) for s in (a, b) for r in (lo, hi)]
    return p, q, menu, (0, 2) if calm(p, menu) else (None, None), ("support", "support")


def wager_first(rng):
    """Early: a wager and the same low card in two closed colors, and high cards in one."""
    lo = int(rng.integers(2, 5))
    top = sorted(int(x) for x in rng.choice(np.arange(6, 11), 3, replace=False))
    if lo + sum(top) < 27 or sum(top) < 24:
        return None
    made = mirror(rng, int(rng.integers(30, 40)), lambda a, b: {
        card(a, -1): H, card(b, -1): H, card(a, lo): H, card(b, lo): H,
        **{card(a, t): H for t in top}}, True)  # fmt: skip
    if not made:
        return None
    a, b, p, q = made
    menu = [(card(s, r), True, 0) for s in (a, b) for r in (-1, lo)]
    return p, q, menu, (0, 2) if calm(p, menu) else (None, None), ("wager", "wager")


def no_skip(rng):
    """Early: the same card in two open colors. It follows the top of one and skips in the other."""
    r = int(rng.integers(6, 9))
    bets = int(rng.integers(0, 2))
    made = mirror(rng, int(rng.integers(30, 38)), lambda a, b: {
        card(a, r): H, card(b, r): H, card(a, r - 1): M, card(b, 2): M,
        **{card(s, -1 - i): M for s in (a, b) for i in range(bets)}}, True)  # fmt: skip
    if not made:
        return None
    a, b, p, q = made
    menu = [(card(s, r), play, 0) for s in (a, b) for play in (True, False)]
    return p, q, menu, (0, 2) if calm(p, menu) else (None, None), ("no_skip", "no_skip")


def safe_discard(rng):
    """The same card in two colors, useless to me. The rival has passed it in one of them."""
    r = int(rng.integers(4, 9))
    bets = int(rng.integers(1, 3))
    if r * (bets + 1) < 12:
        return None
    above, below = int(rng.integers(r + 1, 10)), int(rng.integers(2, r))
    mine = int(rng.integers(r + 1, 11))
    if mine == above:
        return None
    suits = {}

    def build(a, b):
        suits["c"] = c = int(rng.choice([s for s in range(5) if s not in (a, b)]))
        suits["d"] = d = int(rng.choice([s for s in range(5) if s not in (a, b, c)]))
        x = int(rng.integers(7, 11))
        suits["x"] = card(d, x)
        return {
            card(a, r): H, card(b, r): H, card(a, mine): M, card(b, mine): M,
            card(a, below): R, card(b, below): R, card(a, above): R,
            **{card(s, -1 - i): R for s in (a, b) for i in range(bets)},
            card(c, 10): H,
            card(d, x): H, card(d, 2): R, card(d, -1): R,
        }  # fmt: skip

    made = mirror(rng, int(rng.integers(14, 27)), build, True)
    if not made:
        return None
    a, b, p, q = made
    ten, feed = card(suits["c"], 10), suits["x"]
    # A lone ten ends its color at minus ten or less. The fourth card feeds another open color.
    if p.cards(M, ten // 12) or dead(p, feed, R) or p.playable(feed) and p.cards(M, feed // 12):
        return None
    if gain_of(p, feed) < 12:
        return None
    menu = [(card(a, r), False, 0), (card(b, r), False, 0), (ten, True, 0), (feed, False, 0)]
    return p, q, menu, (0, 1) if calm(p, menu) else (None, None), ("safe", "safe")


def gain_of(pos, c):
    """Points of a card for the rival, in a color the rival has opened."""
    own = pos.cards(R, c // 12)
    return points(sorted([*own, c])) - points(own) if own else 0


def can_pay(rng):
    """A closed color that cannot reach twenty, or that is paid for by the hand."""
    s = int(rng.integers(5))
    lo = int(rng.integers(2, 5))
    mid = int(rng.integers(lo + 2, 8))
    hi = int(rng.integers(8, 10))
    if mid >= hi or lo + mid + hi > 17 or lo + mid + hi + 10 < 26:
        return None
    rest = [r for r in range(2, 10) if r not in (lo, mid, hi)]
    keys = {card(s, r): R for r in rest} | {card(s, 10): R}
    keys |= {card(s, r): H for r in (lo, mid, hi)}
    # No wager is left to wait for. Otherwise a turn of patience could be worth it.
    keys |= {card(s, -1 - i): R for i in range(3)}
    # Four turns are guaranteed and four cards are to be played, so there is no time to wait.
    p = compose(rng, int(rng.integers(7, 9)), keys, closed=(s,))
    if p is None or most(p, s, least=1) > -3:
        return None
    spare = [c for c in p.cards(H) if useless(p, c) and c // 12 != s]
    if len(spare) < 2:
        return None
    d, e = (int(c) for c in rng.choice(spare, 2, replace=False))
    q = p.copy()
    q.move(card(s, 10), H)
    q.move(e, P)
    if not q.valid() or not useless(q, d):
        return None
    menu = [(d, False, 0), (card(s, lo), True, 0), (card(s, mid), True, 0), (card(s, hi), True, 0)]
    ok = calm(p, menu) and calm(q, [*menu, (card(s, 10), True, 0)])
    return p, q, menu, (0, 1) if ok else (None, None), ("cannot_pay", "pays")


def take_pile(rng):
    """A card on a pile that follows my color, or that I have already passed."""
    s = int(rng.integers(5))
    z = int(rng.integers(6, 9))
    bets = int(rng.integers(1, 3))
    high = 9
    keys = {card(s, z): P, card(s, high): P, card(s, z - 1): M, card(s, 10): R}
    keys |= {card(s, -1 - i): M for i in range(bets)}
    p = compose(rng, int(rng.integers(14, 27)), keys, closed=(s,), tops=[card(s, z)])
    if p is None:
        return None
    q = p.copy()
    q.move(card(s, high), M)
    d = junk(p, rng)
    if d is None or not q.valid() or not useless(q, d):
        return None
    others = [i for i in range(5) if i not in (s, d // 12) and p.piles[i]
              and all(useless(p, c) for c in p.piles[i][-2:])]  # fmt: skip
    live = [c for c in q.cards(U) if rank(c) and q.cards(M, c // 12) and q.playable(c)]
    if len(others) < 2 or len(live) < 4:
        return None
    x, y = (int(i) for i in rng.choice(others, 2, replace=False))
    menu = [(d, False, s + 1), (d, False, 0), (d, False, x + 1), (d, False, y + 1)]
    return p, q, menu, (0, 1), ("take", "passed")


FORMS = {
    # name: area, form, grade
    "low_then_high": ("timing", low_then_high, "P"),
    "stretch": ("finish", stretch, "P"),
    "fetch": ("finish", fetch, "P"),
    "open_small": ("opening", open_small, "R"),
    "wager_first": ("opening", wager_first, "R"),
    "can_pay": ("opening", can_pay, "R"),
    "no_skip": ("timing", no_skip, "R"),
    "safe_discard": ("denial", safe_discard, "R"),
    "take_pile": ("timing", take_pile, "R"),
}
LAST = {"bonus": "score", "wager": "score", "late_open": "opening"}


def describe(pos, move):
    c, play, source = move
    draw = (
        "덱"
        if source == 0
        else f"{NAMES[source - 1]} 더미의 {rank(pos.piles[source - 1][-1]) or '투자'}"
    )
    return f"{NAMES[c // 12]} {rank(c) or '투자'} {'내기' if play else '버리기'} + {draw} 뽑기"


def legal(pos, move):
    c, play, source = move
    return (
        pos.loc[c] == H
        and (not play or pos.playable(c))
        and (source == 0 or bool(pos.piles[source - 1]) and (play or source - 1 != c // 12))
    )


def build(split, wanted, tries=400000):
    rng = np.random.default_rng(SEEDS[split])
    items, known, report, number = [], set(), {}, 0

    def add(name, area, grade, views):
        nonlocal number
        for view, (pos, menu, answer, reason) in enumerate(views):
            order = rng.permutation(4).tolist()
            item = dict(
                set=number, view=view, area=area, type=name, grade=grade, deck_left=pos.deck,
                **L.history(pos, int(rng.integers(1 << 30))),
                options=[
                    dict(card=menu[k][0], play=menu[k][1], draw=menu[k][2],
                         action=L.action(pos, menu[k]), text=describe(pos, menu[k]))
                    for k in order
                ],
                answer=order.index(answer), reason=reason,
            )  # fmt: skip
            again = L.rebuild(item)
            if again.key() != pos.key() or not all(legal(pos, m) for m in menu):
                raise ValueError(f"{name}: the position does not replay")
            items.append(item)
        number += 1

    for name, area in LAST.items():
        bases = []
        while len(bases) < 150 * wanted:
            p = compose(rng, int(rng.integers(1, 6)), {}, busy=0.9, filler=lambda p, c: True)
            if p:
                bases.append(p)
        sets, tried, _ = L.generate(
            name, bases, rng, 0, wanted, 10**9, None, False, known, lambda *a, **k: None
        )
        kept = 0
        for _, _, views in sets:
            if all(best_gain(v[0], v[1]) == v[2] for v in views):
                add(name, area, "P", [(v[0], v[1], v[2], "last") for v in views])
                kept += 1
        report[name] = (kept, tried)
    for name, (area, form, grade) in FORMS.items():
        kept = tried = 0
        while kept < wanted and tried < tries:
            tried += 1
            made = form(rng)
            if not made or None in made[3] or made[3][0] == made[3][1]:
                continue
            p, q, menu, answers, reasons = made
            if p.key() in known or not all(legal(v, m) for v in (p, q) for m in menu):
                continue
            known.add(p.key())
            add(
                name,
                area,
                grade,
                [(p, menu, answers[0], reasons[0]), (q, menu, answers[1], reasons[1])],
            )
            kept += 1
        report[name] = (kept, tried)
    items = [items[i] for i in rng.permutation(len(items))]
    for i, item in enumerate(items):
        item["id"] = f"v3-{split}-{i + 1:04d}"
    OUT.mkdir(parents=True, exist_ok=True)
    bank = dict(version="lcss-v3-draft", split=split, sha256=L.digest(items), items=items)
    (OUT / f"{split}.json").write_text(json.dumps(bank, ensure_ascii=False) + "\n")
    for name, (kept, tried) in report.items():
        print(f"{name}: {kept} sets from {tried} tries")


def sheet(split, grade="R"):
    """Questions as text, without type, reason or answer."""
    lines = []
    for item in json.loads((OUT / f"{split}.json").read_text())["items"]:
        if item["grade"] not in grade:
            continue
        p = L.rebuild(item)
        show = lambda cards: " ".join(str(rank(c) or "투") for c in cards) or "-"  # noqa: E731
        lines.append(f"## {item['id']} · 덱 {p.deck}장")
        for s in range(5):
            lines.append(
                f"{NAMES[s]}: 내 원정 [{show(p.cards(M, s))}] 상대 원정 [{show(p.cards(R, s))}] "
                f"더미(아래→위) [{show(p.piles[s])}] 내 손 [{show(p.cards(H, s))}]"
            )
        lines += [f"{'ABCD'[k]}. {o['text']}" for k, o in enumerate(item["options"])] + [""]
    path = OUT / f"{split}-sheet.md"
    path.write_text("\n".join(lines))
    print(path, sum(x.startswith("##") for x in lines), "questions")


NOTES = {
    "low": "덱이 3장이면 덱에서 뽑아도 내 차례가 이번을 포함해 두 번 있습니다. 낮은 카드를 먼저 내면 높은 카드까지 둘 다 낼 수 있지만, 높은 카드를 먼저 내면 낮은 카드는 영영 못 냅니다.",
    "high": "덱이 2장입니다. 내가 한 장을 뽑으면 상대가 마지막 장을 뽑아 끝낼 수 있으니 이번이 마지막 차례라고 보아야 합니다. 지금 점수가 가장 큰 카드를 냅니다.",
    "stretch": "더미에서 뽑으면 덱 2장이 그대로라 상대가 바로 끝내지 못하고 내 차례가 한 번 더 옵니다. 낮은 카드와 높은 카드를 둘 다 낼 수 있습니다.",
    "end": "덱이 1장이라 더미에서 뽑아도 상대가 마지막 장을 뽑아 끝낼 수 있습니다. 차례가 더 온다는 보장이 없으니 높은 카드를 내고 직접 끝냅니다.",
    "fetch": "내 원정에 이어 낼 수 있는 카드입니다. 더미에서 뽑으면 덱 2장이 그대로라 상대가 바로 끝내지 못하고, 다음 차례에 낼 수 있습니다.",
    "no_turn": "덱이 1장이라 카드를 가져와도 상대가 바로 끝내면 낼 차례가 없습니다. 상대에게 한 수를 더 주지 말고 덱을 뽑아 끝냅니다.",
    "support": "이어 낼 큰 카드가 손에 있는 색을 엽니다. 차례가 넉넉하므로 낮은 숫자부터 내야 그 점수까지 모두 얻습니다.",
    "wager": "손에 있는 숫자만으로 20을 넘는 색이라 투자하면 이익이 배가 됩니다. 숫자를 먼저 내면 투자 카드는 더 이상 낼 수 없습니다.",
    "no_skip": "바로 이어지는 쪽은 건너뛰는 숫자가 없습니다. 다른 쪽에 내면 사이 숫자를 모두 포기하게 됩니다. 덱이 많이 남았으니 그쪽은 나중에 내도 됩니다.",
    "safe": "두 카드 모두 나는 낼 수 없습니다. 상대도 이미 지나가서 낼 수 없는 쪽을 버려야 점수를 주지 않습니다.",
    "cannot_pay": "이 색에서 아직 낼 수 있는 숫자를 다 모아도 20이 안 됩니다. 열면 반드시 손해이니 아무도 못 쓰는 카드를 버립니다.",
    "pays": "손에 있는 숫자만 다 내도 20을 넘고, 기다릴 투자 카드도 남지 않았습니다. 낮은 숫자부터 내야 모두 낼 수 있습니다.",
    "take": "내 원정에 이어 낼 수 있는 카드이고 투자로 점수가 배가 됩니다. 낼 차례도 넉넉합니다.",
    "passed": "더미 맨 위의 카드는 모두 내가 낼 수 없습니다. 덱에서 새 카드를 뽑습니다.",
}


def exam(split="human"):
    """Questions of the web page, without any value: nothing here was estimated."""
    bank = json.loads((OUT / f"{split}.json").read_text())
    questions = []
    for i in bank["items"]:
        pos = L.rebuild(i)
        last = i["reason"] == "last"
        plays = [o for o in i["options"] if o["play"]]
        questions.append(
            dict(
                {k: i[k] for k in ("id", "set", "area", "grade", "deck", "first", "actions")},
                deck_left=i["deck_left"],
                options=[{k: o[k] for k in ("card", "play", "draw", "text")} for o in i["options"]],
                answer=i["answer"],
                note=" ".join(L.points_text(pos, o["card"], True) for o in plays)
                + " 덱의 마지막 장이므로 지금 점수만 비교합니다."
                if last
                else NOTES[i["reason"]],
            )
        )
    # Keep the two views of a pair apart.
    rng = np.random.default_rng(7)
    while True:
        at = {}
        for k, q in enumerate(questions):
            at.setdefault(q["set"], []).append(k)
        if min(b - a for a, b in at.values()) >= 6:
            break
        questions = [questions[k] for k in rng.permutation(len(questions))]
    path = OUT.parents[2] / "web" / "src" / "exam" / "questions.json"
    data = dict(version=bank["version"], sha256=bank["sha256"], questions=questions)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(path, len(questions))


def freeze(split, *answers):
    """Keep the principle pairs that every blind solver answered right and called obvious."""
    bank = json.loads((OUT / f"{split}.json").read_text())
    solved = [json.loads(Path(a).read_text()) for a in answers]
    bad = {
        i["set"]
        for i in bank["items"]
        if i["grade"] == "R"
        and not all(
            a[i["id"]]["clear"] and "ABCD".index(a[i["id"]]["answer"]) == i["answer"]
            for a in solved
        )
    }
    total, lost = {}, {}
    for i in bank["items"]:
        total.setdefault(i["type"], set()).add(i["set"])
        if i["set"] in bad:
            lost.setdefault(i["type"], set()).add(i["set"])
    gone = {t for t in total if len(lost.get(t, ())) > 0.2 * len(total[t])}
    items = [i for i in bank["items"] if i["set"] not in bad and i["type"] not in gone]
    print(
        {t: f"{len(total[t]) - len(lost.get(t, ()))}/{len(total[t])}" for t in total},
        "dropped",
        gone,
    )
    bank = dict(version=VERSION, split=split, sha256=L.digest(items), items=items)
    BANKS.mkdir(parents=True, exist_ok=True)
    (BANKS / f"{split}.json").write_text(json.dumps(bank, ensure_ascii=False) + "\n")
    print(len(items), "items", bank["sha256"])


def score(split, models, output):
    """Right answers of each model. It picks the most probable of the four options."""
    bank = json.loads((BANKS / f"{split}.json").read_text())
    items = bank["items"]
    if L.digest(items) != bank["sha256"]:
        raise ValueError("The bank does not match its hash")
    positions = [L.rebuild(i) for i in items]
    states = L.stack(positions)
    menus = np.zeros((len(items), 4, 96), bool)
    for i, (item, pos) in enumerate(zip(items, positions)):
        for k, o in enumerate(item["options"]):
            menus[i, k, L.equivalents(pos, o)] = True
    out = {}
    for model in models:
        name, _, path = model.partition("=")
        if name in ("v4", "v5"):
            forced = (
                L.v4_choice(states, menus.any(1)) if name == "v4" else L.v5_choice(states, menus)
            )[0]
            picks = menus[np.arange(len(items)), :, forced].argmax(1)
        else:
            picks = (L.model_probs(path, states)[:, None] * menus).sum(-1).argmax(1)
        out[name] = picks.tolist()
        print(name, int((picks == [i["answer"] for i in items]).sum()), "/", len(items), flush=True)
    Path(output).write_text(json.dumps(dict(sha256=bank["sha256"], picks=out)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("build", "sheet", "exam", "freeze", "score"))
    parser.add_argument("split", choices=SEEDS)
    parser.add_argument("rest", nargs="*", help="sets, blind answer files or NAME=CHECKPOINT")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.split, int(args.rest[0]) if args.rest else 8)
    elif args.command == "freeze":
        freeze(args.split, *args.rest)
    elif args.command == "score":
        score(args.split, args.rest, args.output)
    elif args.command == "sheet":
        sheet(args.split)
    else:
        exam(args.split)


if __name__ == "__main__":
    main()
