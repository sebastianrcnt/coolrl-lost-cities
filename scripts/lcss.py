"""Lost Cities Strategy Suite v2: multiple-choice questions in twin sets.

    python -m scripts.lcss build SPLIT      dev, test or human
    python -m scripts.lcss verify SPLIT     plain-Python replay, legality and hashes
    python -m scripts.lcss exam             questions.json of the web exam
    python -m scripts.lcss check            cheats and a search player on dev
    python -m scripts.lcss score NAME=CHECKPOINT ...   models on dev (v4 and v5 need no file)

Definitions, thresholds and seeds were fixed in docs/plans/lcss-v2.md.
"""

import argparse
import collections
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BANKS = ROOT / "configs" / "lcss-v2"
CACHE = ROOT / "runs" / "tmp" / "lcss"
VERSION = "lcss-v2.0"
EARLY_VERSION = "lcss-v2.1-early"  # docs/plans/lcss-early.md, banks named early-*
AREAS = ("score", "opening", "timing", "denial", "finish")
U, H, M, R, P = range(5)  # unseen, my hand, my expedition, rival's expedition, pile
NAMES = ("빨강", "파랑", "초록", "노랑", "보라")

# Seed, sets wanted per type and most candidate pairs tried per type.
SPLITS = {"dev": (90101, 16, 1500), "test": (90202, 0, 9000), "human": (90303, 0, 3000),
          "early-dev": (90404, 0, 6000), "early-test": (90505, 0, 30000),
          "early-human": (90606, 0, 12000)}  # fmt: skip
GAMES = {"dev": 1024, "test": 2048, "human": 512,
         "early-dev": 4096, "early-test": 8192, "early-human": 4096}  # fmt: skip
SCREEN = 64
PILOT = 128  # Deals for a cheap first look. It can only reject.
DEALS = 1024
EARLY_DEALS = (1024, 8192)  # The pilot and final deals of early questions, which vary more
LEAD = 1.0  # Points over the second option in each reference
SIGMA = 3.0  # The same lead in standard errors
SCREEN_LEAD = 2.5  # The screen is noisy. Spend the long playouts on clear pairs.
DISTRACTOR_GAP = 3.5


def color(c):
    return c // 12


def rank(c):
    """0 for a wager, else 2 to 10."""
    return c % 12 - 1 if c % 12 > 2 else 0


class Pos:
    """Locations of the 60 cards from the mover's side and the order in the piles."""

    def __init__(self, loc, piles):
        self.loc = np.array(loc)
        self.piles = [list(p) for p in piles]

    def copy(self):
        return Pos(self.loc, self.piles)

    def cards(self, where, suit=None):
        found = np.flatnonzero(self.loc == where)
        return [int(c) for c in found if suit is None or c // 12 == suit]

    @property
    def table(self):
        return int((self.loc >= M).sum())

    @property
    def deck(self):
        return 44 - self.table

    def top(self, who, suit):
        mine = self.cards(who, suit)
        return rank(mine[-1]) if mine else -1

    def move(self, card, where):
        if self.loc[card] == P:
            self.piles[card // 12].remove(card)
        if where == P:  # Slides under the pile, so a visible top stays.
            self.piles[card // 12].insert(0, card)
        self.loc[card] = where

    def swap(self, a, b):
        x, y = self.loc[a], self.loc[b]
        self.move(a, y)
        self.move(b, x)

    def playable(self, card):
        top = self.top(M, card // 12)
        return rank(card) > top if rank(card) else top <= 0

    def key(self):
        return (*self.loc.tolist(), *(c for p in self.piles for c in p))

    def valid(self):
        t = self.table
        return (
            len(self.cards(H)) == 8
            and 1 <= self.deck <= 44
            and len(self.cards(M)) <= t // 2
            and len(self.cards(R)) <= (t + 1) // 2
        )

    def repair(self, keep, table, rng):
        """Restore eight cards in hand and the table count without touching ``keep``."""

        def free(where):
            return [c for c in self.cards(where) if c not in keep]

        while len(self.cards(H)) > 8:
            self.move(int(rng.choice(free(H))), U)
        while len(self.cards(H)) < 8:
            # Prefer cards that offer no play, so the two key cards decide.
            pool = [c for c in free(U) + free(P) if not self.playable(c)] or free(U)
            self.move(int(rng.choice(pool)), H)
        while self.table > table:
            pool = [c for c in free(P) if self.piles[c // 12][-1] != c] or free(P)
            if not pool:
                return False
            self.move(int(rng.choice(pool)), U)
        while self.table < table:
            self.move(int(rng.choice(free(U))), P)
        return self.valid()


def points(cards):
    if not cards:
        return 0
    wagers = sum(c % 12 < 3 for c in cards)
    return (sum(map(rank, cards)) - 20) * (1 + wagers) + 20 * (len(cards) >= 8)


def gain(pos, card, play=True):
    mine = pos.cards(M, card // 12)
    return points([*mine, card]) - points(mine) if play else 0


def history(pos, seed=0):
    """A legal round of deck draws that reaches the position. The mover is player 0."""
    rng = np.random.default_rng(seed)
    t = pos.table
    first = t % 2  # The rival leads if an odd number of cards has been placed.
    count = (t // 2, (t + 1) // 2)
    discards = [c for p in pos.piles for c in p]
    # Random merge that keeps the order inside each pile.
    owner = rng.permutation([c // 12 for c in discards]).astype(int)
    left = [list(p) for p in pos.piles]
    discards = [left[s].pop(0) for s in owner]
    turns = [[], []]
    for who, where in enumerate((M, R)):
        plays = pos.cards(where)
        flags = np.array([1] * len(plays) + [0] * (count[who] - len(plays)), int)
        turns[who] = rng.permutation(flags).tolist(), plays
    placed, moves = [[], []], []
    for ply in range(t):
        who = (first + ply) % 2
        flags, plays = turns[who]
        play = flags.pop(0)
        card = plays.pop(0) if play else discards.pop(0)
        placed[who].append(card)
        moves.append((who, card, play))
    unseen = rng.permutation(pos.cards(U)).tolist()
    streams = [placed[0] + pos.cards(H), placed[1] + unseen[:8]]
    deck = streams[0][:8] + streams[1][:8]
    at, actions = [0, 0], []
    for who, card, play in moves:
        held = streams[who][at[who] : at[who] + 8]
        actions.append(12 * sum(c < card for c in held) + 6 * (not play))
        deck.append(streams[who][at[who] + 8])
        at[who] += 1
    return dict(deck=[int(c) for c in deck + unseen[8:]], first=first, actions=actions)


def stack(positions):
    """Engine states with the rival's hand still among the unseen cards."""
    from scripts.lcss_rollout import State

    n = len(positions)
    loc = np.stack([p.loc for p in positions])
    engine = np.array([0, 1, 3, 4, 5], np.int8)[loc]
    slot = np.arange(12)
    top, bets, length = (np.zeros((n, 2, 5), np.int8) for _ in range(3))
    for i, where in enumerate((M, R)):
        on = (loc == where).reshape(n, 5, 12)
        top[:, i] = (on * np.where(slot < 3, 0, slot - 1)).max(-1)
        bets[:, i] = on[..., :3].sum(-1)
        length[:, i] = on.sum(-1)
    pile = np.full((n, 5, 13), -1, np.int8)
    size = np.zeros((n, 5), np.int8)
    for i, p in enumerate(positions):
        for s, cards in enumerate(p.piles):
            pile[i, s, : len(cards)] = cards
            size[i, s] = len(cards)
    table = (loc >= M).sum(1)
    return State(
        deck_order=np.zeros((n, 60), np.int8),
        draw_ptr=(16 + table).astype(np.int32),
        card_loc=engine,
        hand_public=np.zeros((n, 60), bool),
        col_top=top,
        col_hs=bets,
        col_len=length,
        pile=pile,
        pile_len=size,
        to_move=np.zeros(n, np.int8),
        just_discarded=np.full(n, -1, np.int8),
        step_count=table.astype(np.int32),
        done=np.zeros(n, bool),
    )


# Moves are (card, play, source) with source 0 for the deck and 1 to 5 for a pile.
def action(pos, move):
    card, play, source = move
    return 12 * pos.cards(H).index(card) + 6 * (not play) + source


def legal_moves(pos, draws=False):
    out = []
    for card in pos.cards(H):
        if rank(card) == 0 and pos.loc[card - 1] == H and card % 12 > 0:
            continue  # Wagers of a color are interchangeable.
        for play in (True, False):
            if play and not pos.playable(card):
                continue
            out.append((card, play, 0))
            if draws:
                out += [
                    (card, play, s + 1)
                    for s in range(5)
                    if pos.piles[s] and (play or s != card // 12)
                ]
    return out


# ---------------------------------------------------------------- natural positions


def natural(games, seed):
    """Positions of self-play between the rule players and the reference network."""
    import jax
    import jax.numpy as jnp

    from lost_cities_jax.engine import _apply_legal_step, legal_action_mask, reset_from_order
    from scripts.lcss_rollout import pure_rule, v4_rule, v5_rule

    rng = np.random.default_rng(seed)
    decks = np.array([rng.permutation(60) for _ in range(games)], np.int8)
    s = jax.vmap(reset_from_order)(jnp.asarray(decks))
    seats = jnp.asarray(rng.integers(3, size=(games, 2)))
    rules = (v5_rule, v4_rule, pure_rule())

    @jax.jit
    def turn(s, key):
        a, b = jax.random.split(key)
        moves = jnp.stack([f(s) for f in rules])
        who = seats[jnp.arange(games), s.to_move.astype(jnp.int32)]
        move = moves[who, jnp.arange(games)]
        mask = jax.vmap(legal_action_mask)(s)
        other = jax.random.categorical(a, jnp.where(mask, 0.0, -jnp.inf))
        move = jnp.where(jax.random.uniform(b, (games,)) < 0.05, other, move)
        new = jax.vmap(_apply_legal_step)(s, move)
        done = s.done
        return jax.tree.map(
            lambda n, o: jnp.where(done.reshape((-1,) + (1,) * (n.ndim - 1)), o, n), new, s
        )

    out = []
    key = jax.random.PRNGKey(seed)
    for ply in range(70):
        s = turn(s, jax.random.fold_in(key, ply))
        loc, pile, size, me, done = map(
            np.asarray, (s.card_loc, s.pile, s.pile_len, s.to_move, s.done)
        )
        for i in np.flatnonzero(~done):
            m = int(me[i])
            table = np.array([U, H, U, M, R, P] if m == 0 else [U, U, H, R, M, P])
            p = Pos(table[loc[i]], [pile[i, c, : size[i, c]].tolist() for c in range(5)])
            if p.valid():
                out.append(p)
    order = rng.permutation(len(out))
    return [out[i] for i in order]


# ---------------------------------------------------------------- twin templates
# Each returns (base, twin, facts) or None. Only the listed thing changes.


def pick(rng, items):
    return items[int(rng.integers(len(items)))]


def late(pos, rng, deck):
    """The same players' boards with a given deck. Extra cards go under the piles."""
    p = pos.copy()
    return p if p.repair(set(p.cards(H) + p.cards(M) + p.cards(R)), 44 - deck, rng) else None


def last_card(pos, rng, kind):
    p = pos.copy()
    a, b = (int(x) for x in rng.choice(5, 2, replace=False))
    if kind == "bonus":
        w = int(rng.integers(0, 3))
        r = int(rng.integers(9 - w, 11))
        need = 7 - w
    elif kind == "wager":
        w, r = int(rng.integers(1, 3)), int(rng.integers(5, 11))
        need = int(rng.integers(1, 3))
    else:
        w, r, need = 0, int(rng.integers(4, 11)), 1
    if need > r - 2:
        return None
    below = rng.choice(np.arange(2, r), need, replace=False)
    own = [12 * a + i for i in range(w)] + [12 * a + 1 + int(n) for n in below]
    v = int(rng.integers(0, 3))
    y = int(rng.integers(3, 11))
    rival = [12 * b + i for i in range(v)] + [12 * b + 1 + int(rng.integers(2, y))]
    keys = [12 * a + 1 + r, 12 * b + 1 + y]
    for c in [*p.cards(M, a), *p.cards(M, b)]:
        p.move(c, U)
    for c in own + rival:
        p.move(c, M)
    for c in keys:
        p.move(c, H)
    if kind == "bonus":
        changed = 12 * a + 1 + int(pick(rng, below.tolist()))
    elif kind == "wager":
        changed = 12 * a
    else:
        changed = own[0]
    others = [c for c in range(12 * a, 12 * a + 12) if c not in own + keys]
    p.move(int(pick(rng, others)), P)
    keep = set(own + rival + keys + p.piles[a])
    if not p.repair(keep, 43, rng):
        return None
    q = p.copy()
    q.move(changed, P)
    return p, q, dict(card=keys[0], other=keys[1], changed=[changed])


def bonus(pos, rng):
    return last_card(pos, rng, "bonus")


def wager(pos, rng):
    return last_card(pos, rng, "wager")


def late_open(pos, rng):
    return last_card(pos, rng, "open")


def support(pos, rng, low_deck=14, high_deck=34):
    """The same low card in two closed colors. Only one color has cards to follow."""
    if not low_deck <= pos.deck <= high_deck:
        return None
    closed = [s for s in range(5) if not pos.cards(M, s)]
    if len(closed) < 2:
        return None
    a, b = (int(x) for x in rng.choice(closed, 2, replace=False))
    low = int(rng.integers(2, 6))
    high = sorted(int(x) for x in rng.choice(np.arange(max(6, low + 1), 11), 3, replace=False))
    p = pos.copy()
    for s in (a, b):
        for c in p.cards(H, s):
            p.move(c, U)
    if any(p.loc[12 * s + 1 + h] in (R, P) for s in (a, b) for h in [low, *high]):
        return None
    here = [12 * a + 1 + h for h in high]
    there = [12 * b + 1 + h for h in high]
    keys = [12 * a + 1 + low, 12 * b + 1 + low]
    for c in keys + here:
        p.move(c, H)
    if not p.repair(set(keys + here + there + p.cards(M) + p.cards(R)), pos.table, rng):
        return None
    q = p.copy()
    for x, y in zip(here, there):
        if q.loc[y] != U:
            return None
        q.swap(x, y)
    return p, q, dict(card=keys[0], other=keys[1], changed=here + there)


def early_open(pos, rng):
    return support(pos, rng, 30, 43)


def early_wager(pos, rng):
    """One wager of a closed color in hand. Its three numbers are high or low."""
    if not 30 <= pos.deck <= 43:
        return None
    closed = [s for s in range(5) if not pos.cards(M, s)]
    if not closed:
        return None
    a = pick(rng, closed)
    bet = 12 * a
    high, low = (
        [12 * a + 1 + int(x) for x in sorted(rng.choice(np.arange(*span), 3, replace=False))]
        for span in ((6, 11), (2, 6))
    )
    p = pos.copy()
    for c in p.cards(H, a):
        p.move(c, U)
    if any(p.loc[c] in (R, P) for c in [bet, *high, *low]):
        return None
    for c in [bet, *high]:
        p.move(c, H)
    if not p.repair({bet, *high, *low, *p.cards(M), *p.cards(R)}, pos.table, rng):
        return None
    if len(p.cards(H, a)) != 4:  # A card drawn to fill the hand would blur the contrast.
        return None
    q = p.copy()
    for x, y in zip(high, low):
        q.swap(x, y)
    return p, q, dict(card=bet, changed=high + low)


def clock(p, rng, low, high):
    """More deck: buried cards return to the unseen ones, an even number of them."""
    buried = [c for pile in p.piles for c in pile[:-1]]
    n = int(rng.integers(low, high + 1)) * 2
    if len(buried) < n:
        return None
    q = p.copy()
    moved = [int(c) for c in rng.choice(buried, n, replace=False)]
    for c in moved:
        q.move(c, U)
    return q if q.valid() else None


def open_time(pos, rng):
    """A closed color with support, late or with many cards left in the deck."""
    if not 3 <= pos.deck <= 12:
        return None
    closed = [s for s in range(5) if not pos.cards(M, s)]
    if not closed:
        return None
    a = pick(rng, closed)
    ranks = sorted(int(x) for x in rng.choice(np.arange(2, 11), 3, replace=False))
    keys = [12 * a + 1 + r for r in ranks]
    p = pos.copy()
    if any(p.loc[c] == R for c in keys):
        return None
    for c in keys:
        p.move(c, H)
    if not p.repair(set(keys + p.cards(M) + p.cards(R)), pos.table, rng):
        return None
    q = clock(p, rng, 4, 9)
    return q and (p, q, dict(card=keys[0], changed=[]))


def tidy(pos, colors):
    """Take two colors off both boards, out of the hand and off the piles."""
    p = pos.copy()
    for s in colors:
        for c in range(12 * s, 12 * s + 12):
            if p.loc[c] != U:
                p.move(c, U)
    return p


def gap(pos, rng):
    """Two expeditions, each with a card that skips ranks. The skipped cards of one are already
    in its pile, those of the other are unseen. The twin exchanges the two."""
    if not 5 <= pos.deck <= 24:
        return None
    a, b = (int(x) for x in rng.choice(5, 2, replace=False))
    p, table = tidy(pos, (a, b)), pos.table
    start, high = int(rng.integers(2, 5)), int(rng.integers(8, 11))
    skipped = sorted(int(x) for x in rng.choice(np.arange(start + 1, high), 3, replace=False))
    bets = int(rng.integers(0, 2))
    for s in (a, b):
        for c in [12 * s + i for i in range(bets)] + [12 * s + 1 + start]:
            p.move(c, M)
        p.move(12 * s + 1 + high, H)
        rest = [c for c in range(12 * s, 12 * s + 12) if p.loc[c] == U and rank(c) not in skipped]
        rest = [c for c in rest if rank(c) < start]
        p.move(int(pick(rng, rest)), P)
    dead, live = ([12 * s + 1 + r for r in skipped] for s in (a, b))
    for c in dead:
        p.move(c, P)
    keys = [12 * a + 1 + high, 12 * b + 1 + high]
    keep = set(p.cards(M) + p.cards(R) + p.piles[a] + p.piles[b] + keys + live)
    if not p.repair(keep, table, rng) or any(p.loc[c] != U for c in live):
        return None
    q = p.copy()
    for x, y in zip(dead, live):
        q.swap(x, y)
    return p, q, dict(card=keys[0], other=keys[1], changed=dead + live)


def wait_time(pos, rng):
    """A card that skips ranks, late or with many cards left in the deck."""
    if not 1 <= pos.deck <= 8:
        return None
    own = [c for c in pos.cards(H) if pos.top(M, c // 12) >= 0 and rank(c) > 0 and pos.playable(c)]
    own = [c for c in own if rank(c) - max(1, pos.top(M, c // 12)) >= 3]
    if not own:
        return None
    q = clock(pos, rng, 4, 9)
    return q and (pos.copy(), q, dict(card=own[0], changed=[]))


def order(pos, rng):
    """Two cards for one expedition: the last turn, or time for both."""
    if pos.deck != 1:
        return None
    for s in rng.permutation(5):
        two = [c for c in pos.cards(H, int(s)) if rank(c) and pos.playable(c)]
        if len(two) >= 2 and pos.cards(M, int(s)):
            q = clock(pos, rng, 2, 8)
            return q and (pos.copy(), q, dict(card=two[0], other=two[-1], changed=[]))
    return None


def tempting(p, keep, rng):
    """Replace harmless cards in hand by cards the rival can use, so that discards matter."""
    for c in p.cards(H):
        s = c // 12
        harmless = rank(c) <= p.top(R, s) or p.top(R, s) < 0 or p.playable(c) and p.cards(M, s)
        if c in keep or not harmless:
            continue
        pool = [
            x
            for x in p.cards(U)
            if x not in keep
            and rank(x) >= 5
            and rank(x) > p.top(R, x // 12) >= 0
            and not (p.cards(M, x // 12) and p.playable(x))
        ]
        if not pool:
            return False
        p.swap(c, int(pick(rng, pool)))
    return True


def denial_pair(pos, rng, wagers):
    """Two cards I cannot use, each in a color the rival has opened."""
    if not 4 <= pos.deck <= 20:
        return None
    a, b = (int(x) for x in rng.choice(5, 2, replace=False))
    p, table = tidy(pos, (a, b)), pos.table
    mine, low = int(rng.integers(7, 10)), int(rng.integers(2, 6))
    for s in (a, b):
        p.move(12 * s + 1 + low, R)
        if not wagers:
            p.move(12 * s, R)  # One wager in both colors raises the stakes equally.
        p.move(12 * s + 1 + mine, H)
        p.move(int(pick(rng, [x for x in p.cards(U, s) if 0 < rank(x) < mine])), P)
    if wagers:
        here, there = ([12 * s, 12 * s + 1] for s in (a, b))
    else:
        top = int(rng.integers(mine + 1, 11))
        here, there = [12 * a + 1 + top], [12 * b + 1 + top]
    for c in here:
        p.move(c, R)
    keys = [12 * a + 1 + mine, 12 * b + 1 + mine]
    keep = set(p.cards(M) + p.cards(R) + p.piles[a] + p.piles[b] + keys + there)
    if not p.repair(keep, table, rng) or not tempting(p, keep, rng):
        return None
    if any(p.loc[c] != U for c in there) or not p.valid():
        return None
    q = p.copy()
    for x, y in zip(here, there):
        q.swap(x, y)
    return p, q, dict(card=keys[0], other=keys[1], changed=here + there)


def denial(pos, rng):
    """The rival is already past one of the two cards."""
    return denial_pair(pos, rng, False)


def denial_wager(pos, rng):
    """The rival can use both cards, but has invested in one of the colors."""
    return denial_pair(pos, rng, True)


def finish_next(pos, rng):
    """A second scoring card in hand, or a dead card in its place."""
    if not 1 <= pos.deck <= 4 or not any(pos.piles):
        return None
    mine = [s for s in range(5) if pos.top(M, s) >= 0]
    live = [c for c in range(60) if c // 12 in mine and rank(c) >= 6 and pos.loc[c] in (U, H)]
    live = [c for c in live if pos.playable(c)]
    dead = [c for c in range(60) if pos.loc[c] in (U, H) and not pos.playable(c)]
    pairs = [(x, y) for x in live for y in dead if (pos.loc[x] == H) != (pos.loc[y] == H)]
    if not pairs:
        return None
    x, y = pick(rng, pairs)
    q = pos.copy()
    q.swap(x, y)
    p = pos.copy()
    if p.loc[x] != H:
        p, q = q, p
    return p, q, dict(card=x, changed=[x, y])


def finish_rival(pos, rng):
    """High cards for the rival's expeditions: unseen, or out of the game in the piles."""
    if not 1 <= pos.deck <= 4 or not any(pos.piles):
        return None
    tops = {pile[-1] for pile in pos.piles if pile}
    live = [
        c
        for c in range(60)
        if rank(c) >= 6
        and pos.top(R, c // 12) >= 0
        and rank(c) > pos.top(R, c // 12)
        and pos.loc[c] in (U, P)
        and pos.piles[c // 12]
        and c not in tops
    ]
    dead = [c for c in range(60) if pos.loc[c] in (U, P) and c not in tops and c not in live]
    dead = [c for c in dead if pos.piles[c // 12] and not pos.playable(c)]
    p = pos.copy()
    for c in [c for c in live if p.loc[c] == P]:
        out = [d for d in dead if p.loc[d] == U]
        if not out:
            return None
        p.swap(c, out[0])
    q = p.copy()
    changed = live[: int(rng.integers(2, 6))]
    out = [d for d in dead if q.loc[d] == P]
    if len(changed) < 2 or len(out) < len(changed):
        return None
    for c, d in zip(changed, out):
        q.swap(c, d)
    return (p, q, dict(changed=changed)) if p.valid() and q.valid() else None


def finish_pile(pos, rng):
    """The top of one pile: a card I can score, or one I cannot."""
    if not 1 <= pos.deck <= 8:
        return None
    options = []
    for s in range(5):
        top = pos.top(M, s)
        if top < 0 or not pos.piles[s]:
            continue
        cards = [c for c in range(12 * s + 3, 12 * s + 12) if pos.loc[c] in (U, P)]
        good = [c for c in cards if rank(c) > top and rank(c) >= 6]
        bad = [c for c in cards if rank(c) < top]
        if good and bad:
            options.append((pick(rng, good), pick(rng, bad)))
    if not options:
        return None
    good, bad = pick(rng, options)
    s = good // 12
    p = pos.copy()
    for c in (good, bad):
        if p.loc[c] == U:
            p.move(c, P)
    if not p.repair(set(p.piles[s] + p.cards(H) + p.cards(M) + p.cards(R)), pos.table, rng):
        return None
    rest = [c for c in p.piles[s] if c not in (good, bad)]
    q = p.copy()
    p.piles[s] = [*rest, bad, good]
    q.piles[s] = [*rest, good, bad]
    return p, q, dict(card=good, other=bad, changed=[good, bad])


TYPES = {
    # name: area, template, grade, needs inference about unseen cards
    "bonus": ("score", bonus, "A", False),
    "wager": ("score", wager, "A", False),
    "late_open": ("opening", late_open, "A", False),
    "support": ("opening", support, "B", False),
    "open_time": ("opening", open_time, "B", True),
    "gap": ("timing", gap, "B", True),
    "wait_time": ("timing", wait_time, "B", True),
    "order": ("timing", order, "B", False),
    "denial": ("denial", denial, "B", False),
    "denial_wager": ("denial", denial_wager, "B", False),
    "finish_next": ("finish", finish_next, "B", True),
    "finish_rival": ("finish", finish_rival, "B", True),
    "finish_pile": ("finish", finish_pile, "B", True),
    "early_wager": ("opening", early_wager, "B", False),
    "early_open": ("opening", early_open, "B", False),
}
EARLY = ("early_wager", "early_open")


# ---------------------------------------------------------------- options and grading


def tag(pos, move, best):
    card, play, source = move
    s, r, top = card // 12, rank(card), pos.top(M, card // 12)
    if best[:2] == move[:2]:
        return "ends_too_early" if source == 0 else "prolongs"
    if play:
        if top < 0:
            return "opening_cost"
        if r == 0:
            return "wager_risk"
        lower = [c for c in pos.cards(H, s) if 0 < rank(c) < r and pos.playable(c)]
        if lower or r - max(top, 1) >= 2:
            return "skips_ranks"
        return "takes_points_now"
    if pos.cards(M, s) and pos.playable(card):
        return "gives_up_points"
    if pos.top(R, s) >= 0 and r > pos.top(R, s):
        return "feeds_rival"
    return "too_passive"


def distractors(pos, values, twin_values, answers, gap, rng):
    """Two more options, clearly worse in both views, with different mistakes if possible."""
    best = [values[answers[0]], twin_values[answers[1]]]
    pool = [
        m
        for m in values
        if m in twin_values
        and m not in answers
        and values[m] <= best[0] - gap
        and twin_values[m] <= best[1] - gap
    ]
    pool = [pool[i] for i in rng.permutation(len(pool))]
    used = {tag(pos, a, answers[0]) for a in answers}
    out = []
    # A discard at the end is worth zero whatever the card, so one of them is enough.
    for fresh in (True, False):
        for m in pool:
            t = tag(pos, m, answers[0])
            if len(out) < 2 and m not in out and (t not in used or not fresh):
                same = [x for x in [*answers, *out] if x[0] == m[0] and x[2] == m[2]]
                if fresh and same:
                    continue
                out.append(m)
                used.add(t)
    return out if len(out) == 2 else None


def exact(pos, moves):
    return {m: float(gain(pos, m[0], m[1])) for m in moves}


def screen(positions, menus, seed):
    from scripts.lcss_rollout import playouts, v5_rule

    row = [i for i, menu in enumerate(menus) for _ in menu]
    act = [action(positions[i], m) for i, menu in enumerate(menus) for m in menu]
    got = playouts(v5_rule, stack(positions), row, act, SCREEN, seed).mean(1)
    out, at = [], 0
    for menu in menus:
        out.append(dict(zip(menu, got[at : at + len(menu)].tolist())))
        at += len(menu)
    return out


def top(values):
    return max(values, key=values.get)


def unique(values, options):
    v = sorted((values[m] for m in options), reverse=True)
    return v[0] - v[1] >= LEAD


def measure(policy, positions, options, deals, seed):
    """Paired playouts. Per view: means, best option, its lead and the error of the lead."""
    from scripts.lcss_rollout import playouts

    row = np.repeat(np.arange(len(positions)), 4)
    act = [action(p, m) for p, menu in zip(positions, options) for m in menu]
    got = playouts(policy, stack(positions), row, act, deals, seed)
    out = []
    for x in got.reshape(len(positions), 4, deals):
        mean = x.mean(1)
        a, b = np.argsort(-mean, kind="stable")[:2]
        lead = x[a] - x[b]
        out.append((mean, int(a), float(lead.mean()), float(lead.std(ddof=1) / deals**0.5)))
    return out


def confirm(ready, references, seed, dropped, stages=(PILOT, DEALS)):
    """Pairs whose two views pass with every reference on new deals, cheapest test first."""

    def views(pairs):
        return [v for r in pairs for v in r[:2]], [r[3] for r in pairs for _ in range(2)]

    results = [[[], []] for _ in ready]
    alive = list(range(len(ready)))
    for policy in references.values():
        for deals in stages:
            if not alive:
                break
            got = measure(policy, *views([ready[i] for i in alive]), deals, seed + deals)
            keep = []
            for j, i in enumerate(alive):
                two = got[2 * j : 2 * j + 2]
                if deals == stages[0]:
                    # New deals decide. This only saves time on pairs that would fail.
                    if two[0][1] == two[1][1] or min(v[2] for v in two) < LEAD:
                        dropped["rejected_by_pilot"] += 1
                        continue
                else:
                    results[i][0].append(two[0])
                    results[i][1].append(two[1])
                    why = judge(results[i][0])[1] or judge(results[i][1])[1]
                    if why:
                        dropped[why] += 1
                        continue
                keep.append(i)
            alive = keep
    return {i: results[i] for i in alive}


def judge(result):
    """The answer, or why the view is dropped."""
    if len({a for _, a, _, _ in result}) > 1:
        return None, "references_disagree"
    if any(lead < LEAD for _, _, lead, _ in result):
        return None, "lead_too_small"
    if any(lead < SIGMA * se for _, _, lead, se in result):
        return None, "lead_within_noise"
    return result[0][1], None


def generate(name, bases, rng, seed, wanted, tries, references, stays, known, log=print):
    area, make, grade, hidden = TYPES[name]
    draws = area == "finish"
    dropped = collections.Counter()
    sets, tried, at = [], 0, 0
    while len(sets) < wanted and tried < tries and at < len(bases):
        pairs = []
        while len(pairs) < 150 and at < len(bases):
            made = make(bases[at], rng)
            at += 1
            if made and made[0].valid() and made[1].valid():
                pairs.append(made)
        if not pairs:
            break
        tried += len(pairs)
        views = [p for pair in pairs for p in pair[:2]]
        menus = [legal_moves(p, draws) for p in views]
        if grade == "A":
            values = [exact(p, m) for p, m in zip(views, menus)]
        else:
            values = screen(views, menus, seed + tried)
        ready = []
        for i, (p, q, facts) in enumerate(pairs):
            x, y = values[2 * i], values[2 * i + 1]
            answers = top(x), top(y)
            if grade == "A" and any(sum(v == max(w.values()) for v in w.values()) > 1
                                    and max(w.values()) != 0 for w in (x, y)):  # fmt: skip
                dropped["tied_best"] += 1
            elif answers[0] == answers[1]:
                dropped["same_answer"] += 1
            elif answers[1] not in x or answers[0] not in y:
                dropped["option_missing_in_twin"] += 1
            elif draws and answers[0][:2] != answers[1][:2]:
                dropped["placement_changes_too"] += 1
            elif (
                grade == "B"
                and min(x[answers[0]] - x[answers[1]], y[answers[1]] - y[answers[0]]) < SCREEN_LEAD
            ):
                dropped["small_lead_in_screen"] += 1
            elif (
                facts.get("card") is not None
                and not draws
                and not any(a[0] in (facts["card"], facts.get("other")) for a in answers)
            ):
                dropped["about_another_card"] += 1
            else:
                extra = distractors(p, x, y, answers, LEAD if grade == "A" else DISTRACTOR_GAP, rng)
                if extra is None:
                    dropped["no_clear_distractors"] += 1
                    continue
                menu = [*answers, *extra]
                if grade == "A" and not (unique(x, menu) and unique(y, menu)):
                    dropped["tied_best"] += 1
                    continue
                ready.append((p, q, facts, menu, x, y))
        if not ready:
            continue
        got = None if grade == "A" else confirm(
            ready, references, seed + 7 * tried, dropped,
            EARLY_DEALS if name in EARLY else (PILOT, DEALS),
        )  # fmt: skip
        for i, (p, q, facts, menu, x, y) in enumerate(ready):
            if got is None:
                a, b = 0, 1
            elif i in got:
                a, b = (judge(v)[0] for v in got[i])
            else:
                continue
            if a == b:
                dropped["same_answer_confirmed"] += 1
                continue
            if p.key() in known or q.key() in known:
                dropped["duplicate"] += 1
                continue
            known |= {p.key(), q.key()}
            items = []
            for j, (view, best) in enumerate(((p, a), (q, b))):
                if grade == "A":
                    stats = dict(value=[(x, y)[j][m] for m in menu])
                else:
                    res = got[i][j]
                    stats = dict(
                        value=np.mean([r[0] for r in res], 0).round(2).tolist(),
                        by_reference={k: r[0].round(2).tolist() for k, r in zip(references, res)},
                        lead=[round(r[2], 2) for r in res],
                        lead_se=[round(r[3], 2) for r in res],
                    )
                items.append((view, menu, best, stats, "flip"))
            if stays and grade == "A":
                extra = stay(p, menu, a, rng)
                if extra:
                    items.append(extra)
            sets.append((name, facts, items))
            if len(sets) >= wanted:
                break
        log(f"{name}: tried {tried}, kept {len(sets)}, {dict(dropped)}", flush=True)
    return sets, tried, dropped


def stay(pos, menu, best, rng):
    """Move another number of mine under its pile. The values may move, the answer may not."""
    for c in rng.permutation(pos.cards(M)):
        c = int(c)
        if rank(c) == 0 or not pos.piles[c // 12] or len(pos.cards(M, c // 12)) < 2:
            continue
        q = pos.copy()
        q.move(c, P)
        if not all(q.playable(m[0]) for m in menu if m[1]):
            continue
        v = exact(q, legal_moves(q))
        if all(m in v for m in menu) and unique(v, menu) and menu[best] == top(v):
            return q, menu, best, dict(value=[v[m] for m in menu]), "stay"
    return None


# ---------------------------------------------------------------- banks


def label(move, pos):
    card, play, source = move
    name = f"{NAMES[card // 12]} {rank(card) or '투자'}"
    if source is None:
        return f"{name} {'내기' if play else '버리기'}"
    draw = "덱에서 뽑기" if source == 0 else None
    if draw is None:
        c = pos.piles[source - 1][-1]
        draw = f"{NAMES[source - 1]} 더미의 {rank(c) or '투자'} 가져오기"
    return f"{name} {'내고' if play else '버리고'} {draw}"


def pack(sets, rng, split):
    items = []
    for number, (name, facts, views) in enumerate(sets):
        area, _, grade, hidden = TYPES[name]
        for view, (pos, menu, best, stats, role) in enumerate(views):
            shuffle = rng.permutation(4).tolist()
            draws = area == "finish"
            facts_ = {k: v for k, v in facts.items()}
            options = [
                dict(
                    card=menu[k][0],
                    play=menu[k][1],
                    draw=menu[k][2],
                    action=action(pos, menu[k]),
                    text=label(menu[k] if draws else (*menu[k][:2], None), pos),
                    value=round(float(stats["value"][k]), 2),
                    tag="best" if k == best else tag(pos, menu[k], menu[best]),
                    twin_answer=k != best and k < 2,
                )
                for k in shuffle
            ]
            rest = {k: v for k, v in stats.items() if k != "value"}
            if "by_reference" in rest:
                rest["by_reference"] = {
                    k: [v[j] for j in shuffle] for k, v in rest["by_reference"].items()
                }
            items.append(
                dict(
                    set=number,
                    view=view,
                    role=role,
                    area=area,
                    type=name,
                    grade=grade,
                    hidden=hidden,
                    deck_left=pos.deck,
                    **history(pos, int(rng.integers(1 << 30))),
                    options=options,
                    answer=shuffle.index(best),
                    facts=facts_,
                    **rest,
                )
            )
    # Scatter the views of a set.
    for _ in range(500):
        mixed = [items[i] for i in rng.permutation(len(items))]
        last, near = {}, 10**9
        for i, item in enumerate(mixed):
            near = min(near, i - last.get(item["set"], -(10**9)))
            last[item["set"]] = i
        if near >= min(6, len(items) // 8):
            break
    for i, item in enumerate(mixed):
        item["id"] = f"{split}-{i + 1:04d}"
    return mixed


def digest(items):
    text = json.dumps(items, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


# Kept in dev as a record, but outside its area totals and the other banks.
EXCLUDED = ("gap", "denial_wager", "finish_next", "finish_rival")
QUOTA = {  # Sets per type, set by the yield on dev. Human: four pairs per area.
    "test": dict(
        bonus=34, wager=34, late_open=34, support=15, open_time=40, gap=0, wait_time=72, order=30,
        denial=80, denial_wager=0, finish_next=0, finish_rival=0, finish_pile=80,
    ),
    "human": dict(
        bonus=2, wager=2, late_open=1, support=2, open_time=1, gap=0, wait_time=3, order=1,
        denial=4, denial_wager=0, finish_next=0, finish_rival=0, finish_pile=4,
    ),
    "early-dev": dict.fromkeys(EARLY, 16),
    "early-test": dict.fromkeys(EARLY, 40),
    "early-human": dict.fromkeys(EARLY, 4),
}  # fmt: skip


def quota(split):
    return QUOTA.get(split) or {t: SPLITS[split][1] for t in TYPES if t not in EARLY}


def version(split):
    return EARLY_VERSION if split.startswith("early") else VERSION


def build(split, only=None, output=None, tries=None):
    from scripts.lcss_rollout import pure_rule, v4_rule, v5_rule

    seed, _, most = SPLITS[split]
    tries = tries or most
    start = time.time()
    pure = pure_rule()
    bases = natural(GAMES[split], seed)
    print(len(bases), "natural positions", flush=True)
    known = set()
    for other in SPLITS:
        path = BANKS / f"{other}.json"
        if other != split and path.exists():
            for item in json.loads(path.read_text())["items"]:
                known.add(rebuild(item).key())
    sets, report = [], {}
    for k, name in enumerate(TYPES):
        if only and name not in only:
            continue
        rng = np.random.default_rng([seed, k])
        mixed = [bases[i] for i in rng.permutation(len(bases))]
        want = quota(split).get(name, 0)
        if want == 0:
            continue
        # Whether to end the round depends on how the rival answers, and V4 hardly ever prolongs.
        third = {"v4_rule": v4_rule} if TYPES[name][0] == "finish" else {}
        references = {"v5_rule": v5_rule, **third, "pure3000": pure}
        # Finished types are kept, so a stopped build can go on.
        cache = CACHE / split / f"{name}.pkl"
        if cache.exists():
            got, report[name] = pickle.loads(cache.read_bytes())
            sets += got
            known |= {view[0].key() for _, _, views in got for view in views}
            print(name, "from", cache, flush=True)
            continue
        got, tried, dropped = generate(
            name, mixed, rng, seed + 100000 * (k + 1), want, tries, references,
            split != "human", known,
        )  # fmt: skip
        sets += got
        report[name] = dict(wanted=want, kept=len(got), tried=tried, dropped=dict(dropped))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps((got, report[name])))
    items = pack(sets, np.random.default_rng([seed, 999]), split)
    bank = dict(
        version=version(split), split=split, seed=seed, sha256=digest(items), generation=report,
        items=items,
    )  # fmt: skip
    path = output or BANKS / f"{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bank, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(path, len(items), "items", bank["sha256"], f"{time.time() - start:.0f} s")
    return bank


def rebuild(item):
    """The position after replaying the stored round in plain Python, with every rule checked."""
    deck, seat = item["deck"], item["first"]
    if sorted(deck) != list(range(60)):
        raise ValueError("Not a full deck")
    hands = [sorted(deck[:8]), sorted(deck[8:16])]
    boards, piles, at = [set(), set()], [[] for _ in range(5)], 16
    for move in item["actions"]:
        card = hands[seat].pop(move // 12)
        if move % 6:
            raise ValueError("Only deck draws are expected")
        if move % 12 < 6:
            suit = [c for c in boards[seat] if c // 12 == card // 12]
            if suit and (max(map(rank, suit)) >= max(rank(card), 1)):
                raise ValueError("Illegal play")
            boards[seat].add(card)
        else:
            piles[card // 12].append(card)
        hands[seat] = sorted([*hands[seat], deck[at]])
        at += 1
        seat = 1 - seat
    if seat != 0 or 60 - at != item["deck_left"] or at >= 60:
        raise ValueError("Wrong turn or deck size")
    loc = np.zeros(60, int)
    loc[hands[0]], loc[sorted(boards[0])], loc[sorted(boards[1])] = H, M, R
    for pile in piles:
        loc[pile] = P
    return Pos(loc, piles)


def load(split):
    bank = json.loads((BANKS / f"{split}.json").read_text())
    if bank["version"] != version(split) or digest(bank["items"]) != bank["sha256"]:
        raise ValueError(f"The {split} bank does not match its hash")
    return bank


def verify(split):
    from scripts.lcss_rollout import legal

    items = load(split)["items"]
    positions = [rebuild(i) for i in items]
    masks = legal(stack(positions))
    groups = collections.defaultdict(list)
    for item, pos, mask in zip(items, positions, masks):
        groups[item["set"]].append(item)
        actions = [o["action"] for o in item["options"]]
        if len(set(actions)) != 4 or not mask[actions].all():
            raise ValueError(f"Illegal option in {item['id']}")
        value = [o["value"] for o in item["options"]]
        if item["area"] != "finish" and any(o["draw"] for o in item["options"]):
            raise ValueError("The draw should be fixed")
        if item["grade"] == "A":
            want = [gain(pos, o["card"], o["play"]) for o in item["options"]]
            if pos.deck != 1 or want != value or value.count(max(value)) != 1:
                raise ValueError(f"Wrong points in {item['id']}")
            if max(exact(pos, legal_moves(pos)).values()) != max(value):
                raise ValueError("A better move is missing")
        elif min(item["lead"]) < LEAD or len(item["lead"]) < 2 + (item["area"] == "finish"):
            raise ValueError("Lead below the threshold")
        if value[item["answer"]] != max(value):
            raise ValueError("Wrong answer")
    for views in groups.values():
        flips = [v for v in views if v["role"] == "flip"]
        menus = {
            tuple(sorted((o["card"], o["play"], o["draw"]) for o in v["options"])) for v in views
        }
        picks = {
            tuple(v["options"][v["answer"]][k] for k in ("card", "play", "draw")) for v in flips
        }
        if len(flips) != 2 or len(menus) != 1 or len(picks) != 2:
            raise ValueError("Broken twin set")
    if len({p.key() for p in positions}) != len(items):
        raise ValueError("Repeated position")
    count = collections.Counter((i["area"], i["type"], i["grade"]) for i in items)
    print(split, len(items), "items", len(groups), "sets verified")
    for key, n in sorted(count.items()):
        print(
            " ",
            *key,
            n,
            "items",
            len({i["set"] for i in items if (i["area"], i["type"], i["grade"]) == key}),
            "sets",
        )


# ---------------------------------------------------------------- the human exam

REASONS = {
    "best": "",
    "ends_too_early": "너무 일찍 끝냅니다",
    "prolongs": "끌어도 얻는 것이 적습니다",
    "opening_cost": "새 원정의 비용 20점을 메우기 어렵습니다",
    "wager_risk": "투자를 더해 손해가 커질 수 있습니다",
    "skips_ranks": "사이 숫자를 건너뜁니다",
    "takes_points_now": "지금 급한 카드가 아닙니다",
    "gives_up_points": "낼 수 있는 점수를 버립니다",
    "feeds_rival": "상대가 쓸 수 있는 카드를 줍니다",
    "too_passive": "더 나은 수를 미룹니다",
}


# On the last move nothing comes later, so only the points count.
LAST_REASONS = {
    "skips_ranks": "점수가 더 큰 수가 있습니다",
    "takes_points_now": "점수가 더 큰 수가 있습니다",
    "too_passive": "버리면 점수가 그대로입니다",
}


def name(c):
    return f"{NAMES[c // 12]} {rank(c) or '투자'}"


def names(cards):
    """Cards grouped by color, such as 빨강 5·7, 파랑 9."""
    groups = collections.defaultdict(list)
    for c in sorted(cards):
        groups[c // 12].append(str(rank(c) or "투자"))
    return ", ".join(f"{NAMES[s]} {'·'.join(v)}" for s, v in groups.items())


def points_text(pos, card, play):
    if not play:
        return f"{name(card)} 버리기는 0점입니다."
    mine, s = pos.cards(M, card // 12), NAMES[card // 12]
    total = f"{gain(pos, card):+d}점".replace("-", "−")
    bets = sum(rank(c) == 0 for c in mine)
    if not mine:
        return f"{name(card)} 내기는 새 원정이라 비용 20점을 내고 {total}입니다."
    if rank(card) == 0:
        return f"{name(card)} 내기는 지금까지의 손해가 한 배 더 늘어 {total}입니다."
    parts = [f"{rank(card)}점" + (f" × {bets + 1}배" if bets else "")]
    if len(mine) == 7:
        parts.append(f"{s}의 여덟째 카드라 보너스 20점")
    return f"{name(card)} 내기는 {', '.join(parts)}, 모두 {total}입니다."


def note(item):
    """What the view shows about the changed thing. Playout answers are not derived from it."""
    pos, facts, view = rebuild(item), item["facts"], item["view"]
    kind, changed = item["type"], item["facts"]["changed"]
    if item["grade"] == "A":
        plays = [o for o in item["options"] if o["card"] in (facts["card"], facts["other"])]
        return " ".join(points_text(pos, o["card"], o["play"]) for o in plays)
    turns = f"덱이 {pos.deck}장 남아, 둘 다 덱에서 뽑으면 내 차례는 이번을 포함해 {(pos.deck + 1) // 2}번입니다."
    if kind == "early_wager":
        held = [c for c in pos.cards(H, facts["card"] // 12) if rank(c)]
        return f"손에 있는 {names(held)}의 합은 {sum(map(rank, held))}입니다. {turns}"
    if kind in ("support", "early_open"):
        held = {c // 12: [] for c in (facts["card"], facts["other"])}
        for c in pos.cards(H):
            if c // 12 in held and c not in (facts["card"], facts["other"]):
                held[c // 12].append(c)
        return " ".join(
            f"{NAMES[s]}은 뒤이어 낼 {names(v)} 카드가 손에 있습니다."
            if v
            else f"{NAMES[s]}은 뒤이어 낼 카드가 손에 없습니다."
            for s, v in held.items()
        )
    if kind == "open_time":
        held = pos.cards(H, facts["card"] // 12)
        return (
            f"{turns} 손에 있는 {names(held)}의 숫자를 다 내면 합이 {sum(map(rank, held))}입니다."
        )
    if kind in ("wait_time", "order"):
        return turns
    keys = (facts.get("card"), facts.get("other"))
    if kind == "gap":
        skipped = {k: [c for c in changed if c // 12 == k // 12] for k in keys}
        return " ".join(
            f"{name(k)}까지 건너뛰는 {names(v)} 카드는 "
            + ("이미 버린 더미 속에 있습니다." if pos.loc[v[0]] == P else "아직 나오지 않았습니다.")
            for k, v in skipped.items()
        )
    if kind == "denial":
        return " ".join(
            f"상대의 {NAMES[k // 12]} 원정은 {pos.top(R, k // 12)}까지 가서 {name(k)} 카드를 "
            + ("낼 수 있습니다." if pos.top(R, k // 12) < rank(k) else "낼 수 없습니다.")
            for k in keys
        )
    if kind == "denial_wager":
        bets = {k: sum(rank(c) == 0 for c in pos.cards(R, k // 12)) for k in keys}
        return " ".join(
            f"상대의 {NAMES[k // 12]} 원정에는 투자가 "
            + (f"{n}장 있어 숫자 점수가 {n + 1}배입니다." if n else "없습니다.")
            for k, n in bets.items()
        )
    if kind == "finish_next":
        left = [c for c in pos.cards(H) if rank(c) and pos.top(M, c // 12) >= 0 and pos.playable(c)]
        return f"{turns} 이미 연 원정에 낼 수 있는 손패는 {names(left) or '없음'}입니다."
    if kind == "finish_rival":
        state = (
            "아직 보이지 않습니다. 상대 손에 있을 수 있습니다" if view == 0 else "이미 버려졌습니다"
        )
        return f"상대가 큰 점수를 낼 수 있는 {names(changed)} 카드는 {state}."
    top = pos.piles[facts["card"] // 12][-1]
    use = "내 원정에 이어 낼 수 있습니다" if pos.playable(top) else "내 원정에 낼 수 없습니다"
    return f"더미 맨 위의 {name(top)} 카드는 {use}."


def exam(split="human"):
    """Questions of the web page. The answers are in the file, but not in the page before grading."""
    bank = load(split)
    questions = [
        dict(
            {
                k: i[k]
                for k in ("id", "set", "area", "grade", "deck", "first", "actions", "deck_left")
            },
            options=[
                dict(
                    {k: o[k] for k in ("card", "play", "draw", "text", "value")},
                    why=(REASONS | (LAST_REASONS if i["grade"] == "A" else {}))[o["tag"]],
                )
                for o in i["options"]
            ],
            answer=i["answer"],
            note=note(i),
        )
        for i in bank["items"]
    ]
    path = ROOT / "web" / "src" / "exam" / "questions.json"
    data = dict(version=VERSION, sha256=bank["sha256"], questions=questions)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(path, len(questions))


# ---------------------------------------------------------------- scoring


def tally(items, picks):
    """Item and set accuracy by area and grade, and by type."""
    out = {}
    for key in ("area", "type"):
        groups = collections.defaultdict(list)
        for item, pick_ in zip(items, picks):
            if key == "area" and item["type"] in EXCLUDED:
                continue
            groups[f"{item[key]} {item['grade']}"].append((item["set"], pick_ == item["answer"]))
        for name, rows in groups.items():
            sets = collections.defaultdict(list)
            for s, hit in rows:
                sets[s].append(hit)
            out[name] = dict(
                items=len(rows), item=float(np.mean([h for _, h in rows])),
                sets=len(sets), set=float(np.mean([all(v) for v in sets.values()])),
            )  # fmt: skip
    return out


def cheats(items):
    rng = np.random.default_rng(5)

    def by(score):
        return [max(range(4), key=lambda k: score(item["options"][k])) for item in items]

    size = lambda o: rank(o["card"])  # noqa: E731
    return {
        "random": rng.integers(4, size=len(items)).tolist(),
        "highest_card": by(lambda o: (size(o), o["play"], -o["draw"])),
        "always_discard": by(lambda o: (not o["play"], -size(o), -o["draw"])),
        "always_play": by(lambda o: (o["play"], -size(o), -o["draw"])),
        "always_deck": by(lambda o: (o["draw"] == 0, o["play"], size(o))),
        "always_pile": by(lambda o: (o["draw"] > 0, o["play"], size(o))),
        "points_now": [
            max(range(4), key=lambda k: gain(p, i["options"][k]["card"], i["options"][k]["play"]))
            for i, p in zip(items, map(rebuild, items))
        ],
    }


def table(results, key):
    names = sorted({n for r in results.values() for n in r if n.split()[0] in key})
    print("| |" + "|".join(names) + "|\n|---|" + "---:|" * len(names))
    for who, r in results.items():
        print(
            f"| {who} |"
            + "|".join(f"{100 * r[n]['item']:.0f} / {100 * r[n]['set']:.0f}" for n in names)
            + "|"
        )


def check(other=None, split="dev"):
    from scripts.lcss_rollout import playouts, pure_rule, v4_rule

    items = load(split)["items"]
    picks = cheats(items)
    positions = [rebuild(i) for i in items]
    act = [o["action"] for i in items for o in i["options"]]
    got = playouts(v4_rule, stack(positions), np.repeat(np.arange(len(items)), 4), act, DEALS, 777)
    picks["search_v4"] = got.mean(1).reshape(-1, 4).argmax(1).tolist()
    if other:  # A player that is no reference anywhere, for the finish area above all.
        got = playouts(pure_rule(other), stack(positions), np.repeat(np.arange(len(items)), 4),
                       act, DEALS, 778)  # fmt: skip
        picks["search_other"] = got.mean(1).reshape(-1, 4).argmax(1).tolist()
    results = {k: tally(items, v) for k, v in picks.items()}
    table(results, AREAS)
    table(results, TYPES)
    return results


def model_probs(checkpoint, states):
    import jax
    import jax.numpy as jnp

    from lost_cities_jax.native import load_native
    from scripts.lcss_rollout import net_logits
    from scripts.strategy_bench import load_run

    path = Path(checkpoint)
    actor = load_run(path)[0] if path.is_dir() else load_native(path)[0]
    return np.asarray(jax.nn.softmax(net_logits(actor, jax.tree.map(jnp.asarray, states)), -1))


def v4_choice(states, menus):
    """V4 with only the four options allowed, and its free move."""
    import jax
    import jax.numpy as jnp

    from lost_cities_jax import expert

    s = jax.tree.map(jnp.asarray, states)
    free = np.asarray(jax.vmap(expert.expert_v4_action)(s))
    original = expert.legal_action_mask

    def limited(state, allowed):
        expert.legal_action_mask = lambda _: allowed
        return expert.expert_v3_action(state)

    try:
        forced = np.asarray(jax.vmap(limited)(s, jnp.asarray(menus)))
    finally:
        expert.legal_action_mask = original
    # The real V4 reviews its move on the last card. Keep that when it is an option.
    return np.where(menus[np.arange(len(free)), free], free, forced), free


def v5_choice(states, menus):
    """V5's comparison on 256 deals with only the four options as candidates, and its free move."""
    import jax
    import jax.numpy as jnp

    from lost_cities_jax import expert_v5 as v5
    from lost_cities_jax.engine import current_hand_sorted

    def limited(state, menu):
        rule = v5._scores(state)[menu]
        hand = current_hand_sorted(state).astype(jnp.int32)
        seed = state.step_count * 64007 + (hand * jnp.arange(1, 9) ** 3).sum() + 123
        keys = jax.random.split(jax.random.PRNGKey(seed), 256)
        boards = jax.vmap(v5._sample_board, (None, 0))(state, keys)
        mean = jax.vmap(lambda a: jax.vmap(v5._simulate, (0, None))(boards, a))(menu).mean(1)
        total = mean + 0.21 * jnp.maximum(rule - rule.max(), -45.0)
        # V5 never considers moves that its rule excludes, unless every option is one.
        return menu[jnp.argmax(jnp.where((rule < -500) & (rule.max() > -500), -jnp.inf, total))]

    s = jax.tree.map(jnp.asarray, states)
    both = jax.jit(lambda x: (limited(*x), v5.expert_v5_action(x[0])))
    forced, free = jax.lax.map(both, (s, jnp.asarray(menus.argmax(-1))), batch_size=32)
    return np.asarray(forced), np.asarray(free)


def equivalents(pos, option):
    """Action ids of the option. Wagers of one color in hand are the same card."""
    hand, card = pos.cards(H), option["card"]
    same = [c for c in hand if c == card or rank(card) == rank(c) == 0 and c // 12 == card // 12]
    return [12 * hand.index(c) + 6 * (not option["play"]) + option["draw"] for c in same]


def score(models, split="dev", output=None):
    items = load(split)["items"]
    positions = [rebuild(i) for i in items]
    states = stack(positions)
    menus = np.zeros((len(items), 4, 96), bool)
    for i, (item, pos) in enumerate(zip(items, positions)):
        for k, o in enumerate(item["options"]):
            menus[i, k, equivalents(pos, o)] = True
    results, outside = {}, {}
    for model in models:
        name, _, checkpoint = model.partition("=")
        if name in ("v4", "v5"):
            forced, free = (
                v4_choice(states, menus.any(1)) if name == "v4" else v5_choice(states, menus)
            )
            prob = np.eye(96)[free]
            picks = menus[np.arange(len(items)), :, forced].argmax(1)
        else:
            prob = model_probs(checkpoint, states)
            picks = (prob[:, None] * menus).sum(-1).argmax(1)
        inside = (prob * menus.any(1)).sum(1)
        # Areas other than finish fix the draw: compare placements with any draw as well.
        wide = np.repeat(menus.any(1).reshape(-1, 16, 6).any(-1), 6, axis=1)
        outside[name] = {
            a: (
                float(1 - inside[at].mean()),
                float(1 - (prob * wide).sum(1)[at].mean()),
            )
            for a in sorted({f"{i['area']} {i['grade']}" for i in items})
            if (
                at := np.array(
                    [f"{i['area']} {i['grade']}" == a and i["type"] not in EXCLUDED for i in items]
                )
            ).any()
        }
        results[name] = tally(items, picks)
    table(results, AREAS)
    table(results, TYPES)
    print("\nProbability outside the options (exact move, placement with any draw)")
    for name, r in outside.items():
        print(name, {a: f"{100 * x:.0f}% / {100 * y:.0f}%" for a, (x, y) in r.items()})
    if output:
        output.write_text(json.dumps(dict(split=split, results=results, outside=outside)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "verify"):
        one = sub.add_parser(name)
        one.add_argument("split", choices=SPLITS)
        if name == "build":
            one.add_argument("--only", nargs="*")
            one.add_argument("--output", type=Path)
            one.add_argument("--tries", type=int)
    sub.add_parser("exam")
    one = sub.add_parser("check")
    one.add_argument("--other", type=Path, help="Checkpoint of a search player")
    one.add_argument("--split", choices=("dev", "early-dev"), default="dev")
    one = sub.add_parser("score")
    one.add_argument("models", nargs="+", metavar="NAME=CHECKPOINT")
    one.add_argument("--split", choices=SPLITS, default="dev", help="test: fix models first")
    one.add_argument("--output", type=Path, help="Results as JSON")
    args = parser.parse_args()
    if args.command == "build":
        build(args.split, args.only, args.output, args.tries)
    elif args.command == "verify":
        verify(args.split)
    elif args.command == "exam":
        exam()
    elif args.command == "check":
        check(args.other, args.split)
    else:
        score(args.models, args.split, args.output)


if __name__ == "__main__":
    main()
