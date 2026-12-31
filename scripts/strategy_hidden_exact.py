"""Bounds on final-round decisions with two deck cards and a hidden opposing hand.

Input is the 60-card location vector the actor sees (strategy_data channels:
0 hand, 1 own board, 2 their board, 3 pile top, 4 buried discard, 5 known
opposing card, 6 unseen). Two of the unseen cards are in the deck. The rest are
in the opposing hand. Values are changes in (my points - their points).

For each action and each possible opposing hand h we return
  low:  what a fixed continuation, blind to h, secures against EVERY reply;
  high: a cap against ONE reply that only needs h and public cards, even if I
        see everything and play any continuation.
If low[a] > high[x] for each h, x has a strictly smaller worst-case value than
a under any belief about h. Averaging over h gives the uniform-belief claim.
It is not a claim that a beats x against every particular opponent.

Stock draws, immediate gain G: they can stop with their best single gain B.
If they continue, I stop for >= 0. So low = high = G - B.
Pile draws: next turn I take my best gain m and draw stock, or stop if one card
is left. They get at most two placements, worth B2 if a pile draw links them:
low = G + m - max(B, B2). They may stop at once (I get m), or extend once and
then draw stock. In the latter case I get at most A2, my best two placements
linked by a pile draw: high = G + min(m - B, max(m, A2) - B2).
The order of buried discards is not in the observation. low takes the worst
order, high the best. Sequences last at most seven plies from here.
See docs/plans/hidden-pairs.md.
"""

from functools import lru_cache
from itertools import combinations
from typing import NamedTuple

import numpy as np

COLORS = range(5)
BLANK = 99


def rank_of(card):
    slot = card % 12
    return slot - 1 if slot > 2 else 0


def columns(cards):
    """Per color (top number, wagers, length)."""
    out = []
    for c in COLORS:
        mine = [x for x in cards if x // 12 == c]
        out.append((max(map(rank_of, mine), default=0), sum(x % 12 < 3 for x in mine), len(mine)))
    return tuple(out)


@lru_cache(maxsize=1 << 18)
def play(cols, card):
    """Return (points gained, columns after) or None when illegal."""
    c, r = card // 12, rank_of(card)
    top, bets, n = cols[c]
    if r <= top and (r or top):
        return None
    gain = r * (1 + bets) if r else -20
    gain += 20 * (n == 7) - 20 * (n == 0)
    after = (max(top, r), bets + (r == 0), n + 1)
    return gain, cols[:c] + (after,) + cols[c + 1 :]


@lru_cache(maxsize=1 << 18)
def best1(cols, hand):
    return max([0] + [p[0] for p in (play(cols, x) for x in hand) if p])


def placements(cols, card):
    """Yield (gain, columns, is_discard)."""
    p = play(cols, card)
    if p:
        yield *p, False
    yield 0, cols, True


def put(piles, card):
    c = card // 12
    return piles[:c] + (piles[c] + (card,),) + piles[c + 1 :]


def take(piles, c, ordered):
    """All states after removing a top. Buried order matters only if ordered."""
    rest = piles[c][:-1]
    if len(rest) < 2 or ordered:
        options = [rest]
    else:
        options = [rest[:i] + rest[i + 1 :] + (rest[i],) for i in range(len(rest))]
    return [piles[:c] + (x,) + piles[c + 1 :] for x in options]


def tops(piles):
    return tuple(p[-1] if p else -1 for p in piles)


@lru_cache(maxsize=1 << 18)
def linked(cols, hand, visible):
    """Best total of two placements joined by a pile draw, and the ways to get it."""
    best, ways = None, []
    for i, card in enumerate(hand):
        rest = hand[:i] + hand[i + 1 :]
        for gain, after, thrown in placements(cols, card):
            kept = best1(after, rest)
            for c, top in enumerate(visible):
                if top < 0 or (thrown and c == card // 12):
                    continue
                p = None if top == BLANK else play(after, top)
                total = gain + (max(kept, p[0]) if p else kept)
                if best is None or total > best:
                    best, ways = total, []
                if total == best:
                    ways.append((card, thrown, c))
    return best, tuple(ways)


class Values(NamedTuple):
    actions: np.ndarray  # legal action IDs, 12*slot + 6*discard + source
    low: np.ndarray  # actions x hands
    high: np.ndarray
    model: np.ndarray  # fixed reply: extend once only if it gains, uniform buried order
    hands: tuple
    useful: np.ndarray  # number of cards in h that they can play for a gain


def parse(loc):
    loc = np.asarray(loc)
    hand, mine, theirs, top, buried, known, unseen = (
        tuple(map(int, np.flatnonzero(loc == k))) for k in range(7)
    )
    piles = tuple(
        tuple(x for x in buried if x // 12 == c) + tuple(x for x in top if x // 12 == c)
        for c in COLORS
    )
    if len(hand) != 8 or len(known) + len(unseen) != 10 or len(top) != sum(map(bool, piles)):
        raise ValueError("Expected a full hand and exactly two deck cards")
    return hand, columns(mine), columns(theirs), piles, known, unseen


def solve(loc, *, piles=None, hands=None, expose=True):
    """Bounds for all legal actions. An explicit piles tuple fixes the buried order.

    expose=False treats buried cards as blanks to isolate the effect of the
    unseen set from that of digging up a buried card.
    """
    hand, mine, theirs, known_piles, known, unseen = parse(loc)
    ordered = piles is not None
    piles = piles or known_piles
    if not expose:
        # A card below its owner's reach for both sides, retaining color and pile height.
        piles = tuple(tuple(-2 - c for _ in p[:-1]) + p[-1:] for c, p in enumerate(piles))
    if hands is None:
        hands = [tuple(sorted(known + h)) for h in combinations(unseen, 8 - len(known))]
    single = np.array([best1(theirs, h) for h in hands])
    ids, low, high, model = [], [], [], []
    for slot, card in enumerate(hand):
        rest = hand[:slot] + hand[slot + 1 :]
        for gain, cols, thrown in placements(mine, card):
            base = 12 * slot + 6 * thrown
            ids.append(base)
            for out in (low, high, model):
                out.append(gain - single)
            laid = put(piles, card) if thrown else piles
            for c in COLORS:
                if not laid[c] or (thrown and c == card // 12):
                    continue
                mine_now = tuple(sorted((*rest, laid[c][-1])))
                m = best1(cols, mine_now)
                states = take(laid, c, ordered)
                rows = [
                    [_reply(cols, mine_now, m, theirs, h, b, s, ordered) for s in states]
                    for h, b in zip(hands, single.tolist(), strict=True)
                ]
                rows = np.array(rows, dtype=float)  # hands x orders x (low, high, model)
                ids.append(base + 1 + c)
                low.append(gain + rows[:, :, 0].min(1))
                high.append(gain + rows[:, :, 1].max(1))
                model.append(gain + rows[:, :, 2].mean(1))
    order = np.argsort(ids)
    return Values(
        np.array(ids)[order],
        *(np.array(x, dtype=float)[order] for x in (low, high, model)),
        tuple(hands),
        np.array([sum((play(theirs, x) or (0,))[0] > 0 for x in h) for h in hands]),
    )


@lru_cache(maxsize=1 << 18)
def _again(cols, hand, piles, c, ordered):
    """My best one or linked two placements after they take pile c: (max, mean) over orders."""
    m = best1(cols, hand)
    best = [linked(cols, hand, tops(s))[0] for s in take(piles, c, ordered)]
    best = [m if x is None else max(m, x) for x in best]
    return max(best), sum(best) / len(best)


@lru_cache(maxsize=1 << 16)
def _seen(cols, visible):
    """Merge tops that cannot score for the drawer, to share work across views.

    Opening a color and following up within two placements always loses points,
    so it never beats stopping, and _reply only uses totals above the latter.
    """
    out = []
    for x in visible:
        p = play(cols, x) if x >= 0 else None
        out.append(x if x < 0 or (p and p[0] > 0) else BLANK)
    return tuple(out)


def _reply(cols, hand, m, theirs, h, b, piles, ordered):
    b2, ways = linked(theirs, h, _seen(theirs, tops(piles)))
    if b2 is None or b2 <= b:
        return m - b, m - b, m - b
    mine = [
        _again(cols, hand, put(piles, card) if thrown else piles, c, ordered)
        for card, thrown, c in ways
    ]
    return m - b2, min(m - b, min(x[0] for x in mine) - b2), mine[0][1] - b2


def acceptable(low, high, weights=None):
    """Actions not proved worse. weights=None demands proof for every hand."""
    if weights is None:
        bad = (low[:, None] > high[None]).all(2).any(0)
    else:
        w = weights / weights.sum()
        bad = (high @ w) < (low @ w).max() - 1e-9
    return ~bad


def kind(values, good):
    """stop: only stock draws survive; extend: only pile draws survive."""
    stock = values.actions[good] % 6 == 0
    return "stop" if stock.all() else "extend" if not stock.any() else "open"


def tilt(values, factor):
    """Belief in which holding each playable card is factor times likelier."""
    return float(factor) ** values.useful


def judge(values):
    """Answer sets per grade, plus whether single hands support opposite answers."""
    n = len(values.hands)
    flat = np.ones(n)
    good = {
        "A": acceptable(values.low, values.high),
        "B": acceptable(values.low, values.high, flat),
        "C": acceptable(values.model, values.model, flat),
    }
    stock = values.actions % 6 == 0
    stop = values.low[stock].max(0)
    with_pile = (~stock).any()
    stops = stop > (values.high[~stock].max(0) if with_pile else -np.inf)
    extends = (values.low[~stock].max(0) if with_pile else -np.inf) > stop
    return dict(
        good=good,
        kind={g: kind(values, x) for g, x in good.items()},
        stop_share=float(np.mean(stops)),
        extend_share=float(np.mean(extends)),
    )
