"""Slow referee for strategy_hidden_exact: enumerate plies with the rules engine.

No gain formula, sequence bound or card pruning is shared with the fast solver.
Every node is a full engine state, legal moves come from the engine's mask and
values are read from the engine's scoreboard. One world fixes the opposing hand,
the deck order and the order of buried discards.

low:  I follow the fixed plan (best immediate score, then stock). The opponent
      tries EVERY legal move on every turn.
high: I try EVERY legal move on every turn. The opponent either always takes the
      best immediate score and draws stock, or first makes one of the pile
      draws that maximize their two-placement total and then does so.
"""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.engine import board_score, legal_action_mask, step
from lost_cities_jax.types import MAX_PILE_SIZE, State

STOCK = np.arange(96) % 6 == 0


@jax.jit
def _masks(states):
    return jax.vmap(legal_action_mask)(states)


@jax.jit
def _apply(states, actions):
    after, _, _ = jax.vmap(step)(states, actions)
    score = jax.vmap(board_score)(after)
    return after, score[:, 0] - score[:, 1]


def _padded(fn, n, *trees, chunk=1 << 15):
    """Fixed power-of-two batches, to bound compilation."""
    parts = []
    for start in range(0, n, chunk):
        size = min(chunk, n - start)
        width = max(64, 1 << (size - 1).bit_length())
        idx = np.minimum(np.arange(width), size - 1) + start
        out = fn(*jax.tree.map(lambda x: x[idx], trees))
        parts.append(jax.tree.map(lambda x: np.asarray(x)[:size], out))
    return jax.tree.map(lambda *xs: np.concatenate(xs), *parts)


def masks(states):
    return _padded(_masks, len(states.done), states)


def apply(states, actions):
    return _padded(_apply, len(actions), states, np.asarray(actions, dtype=np.int32))


def pick(states, idx):
    return jax.tree.map(lambda x: x[idx], states)


def children(states, mask):
    parent, action = np.nonzero(mask)
    after, margin = apply(pick(states, parent), action)
    return parent, action, after, margin


def reduce(op, parent, values, n):
    out = np.full(n, np.inf if op is np.minimum else -np.inf)
    op.at(out, parent, values)
    if not np.isfinite(out).all():
        raise ValueError("Node without a legal move")
    return out


def best_stock(states):
    """Highest immediate margin for the mover among stock draws, lowest ID on ties."""
    sign = np.where(states.to_move == 0, 1, -1)
    parent, action, after, margin = children(states, masks(states) & STOCK)
    score = sign[parent] * margin
    best = reduce(np.maximum, parent, score, len(sign))
    hits = np.flatnonzero(score == best[parent])
    first = hits[np.unique(parent[hits], return_index=True)[1]]
    return pick(after, first), margin[first]


def discard_first(states):
    """Passive reply: throw away the first card and draw stock."""
    return apply(states, np.full(len(states.done), 6))


def play_out(states, margin, free, other=best_stock):
    """Seat `free` tries everything (0 maximizes, 1 minimizes). The other is fixed."""
    value = np.array(margin, dtype=float)
    live = ~states.done
    for seat in (0, 1):
        idx = np.flatnonzero(live & (states.to_move == seat))
        if not len(idx):
            continue
        nodes = pick(states, idx)
        if seat == free:
            parent, _, after, score = children(nodes, masks(nodes))
            op = np.maximum if free == 0 else np.minimum
            value[idx] = reduce(op, parent, play_out(after, score, free, other), len(idx))
        else:
            value[idx] = play_out(*other(nodes), free, other)
    return value


def world(loc, piles, theirs, step_count, deck=None):
    """Seat 0 is the viewer. piles hold the oldest card first. deck is in draw order."""
    loc = np.asarray(loc)
    hidden = np.flatnonzero((loc == 5) | (loc == 6))
    left = [int(x) for x in hidden if x not in theirs]
    deck = left if deck is None else list(deck)
    if len(theirs) != 8 or sorted(deck) != left or not left:
        raise ValueError("Inconsistent hidden cards")
    place = np.select([loc == 0, loc == 1, loc == 2, (loc == 3) | (loc == 4)], CODES[:4], CODES[4])
    place[list(theirs)] = CODES[5]
    cards, slot = np.arange(60), np.arange(60) % 12
    stats = np.zeros((3, 2, 5), np.int8)
    for seat in range(2):
        for c in range(5):
            on = (loc == 1 + seat) & (cards // 12 == c)
            stats[:, seat, c] = (
                max((slot[on & (slot > 2)] - 1).tolist() or [0]),
                *(
                    (on & (slot < 3)).sum(),
                    on.sum(),
                ),
            )
    pile = np.full((5, MAX_PILE_SIZE), -1, np.int8)
    for c, p in enumerate(piles):
        if sorted(p) != np.flatnonzero(((loc == 3) | (loc == 4)) & (cards // 12 == c)).tolist():
            raise ValueError("Wrong pile")
        pile[c, : len(p)] = p
    return State(
        deck_order=np.array([x for x in cards if x not in deck] + deck, np.int8),
        draw_ptr=np.int32(60 - len(deck)),
        card_loc=place.astype(np.int8),
        hand_public=loc == 5,
        col_top=stats[0],
        col_hs=stats[1],
        col_len=stats[2],
        pile=pile,
        pile_len=np.array([len(p) for p in piles], np.int8),
        to_move=np.int8(0),
        just_discarded=np.int8(-1),
        step_count=np.int32(step_count),
        done=np.bool_(False),
    )


def _codes():
    from lost_cities_jax import types as t

    hand, board = t.LOC_P0_HAND, t.LOC_P0_BOARD
    return [hand, board, board + 1, t.LOC_DISCARD, t.LOC_DECK, hand + 1]


CODES = _codes()


def referee(state, actions=None):
    """Return (actions, low, high) by brute force for one fully specified world."""
    root = jax.tree.map(lambda x: np.asarray(x)[None], state)
    start = np.asarray(jax.vmap(board_score)(root))[0]
    start = float(start[0] - start[1])
    mask = masks(root)
    if actions is not None:
        keep = np.zeros(96, bool)
        keep[actions] = True
        mask &= keep
    _, ids, nodes, margin = children(root, mask)
    low = play_out(nodes, margin, free=1)
    high = play_out(nodes, margin, free=0)
    # What could they make at once, and with a pile draw first?
    _, at_once = best_stock(nodes)
    parent, act, after, score = children(nodes, masks(nodes) & ~STOCK)
    if len(parent):
        # Null-move: give them the second placement without my turn in between.
        again = after._replace(to_move=np.ones_like(after.to_move))
        _, total = best_stock(again)
        target = np.full(len(ids), np.inf)
        np.minimum.at(target, parent, total)
        use = (total == target[parent]) & (target < at_once)[parent] & (ids[parent] % 6 != 0)
        if use.any():
            value = play_out(pick(after, use), score[use], free=0)
            np.minimum.at(high, parent[use], value)
    return ids, low - start, high - start


def passive_values(state):
    """My best total per action when the opponent only discards and draws stock.

    Equal on both sides of a pair, so no action can beat another for every
    combination of replies on one side and lose likewise on the other.
    """
    root = jax.tree.map(lambda x: np.asarray(x)[None], state)
    start = np.asarray(jax.vmap(board_score)(root))[0]
    _, ids, nodes, margin = children(root, masks(root))
    return ids, play_out(nodes, margin, free=0, other=discard_first) - float(start[0] - start[1])


def random_world(loc, rng, step_count=42, theirs=None):
    """A uniformly drawn hand, deck order and buried order, or a chosen hand."""
    from scripts.strategy_hidden_exact import parse

    *_, piles, known, unseen = parse(loc)
    if theirs is None:
        deck = rng.permutation(unseen)[:2].tolist()
        theirs = tuple(sorted(set(known + unseen) - set(deck)))
    else:
        deck = rng.permutation(sorted(set(unseen) - set(theirs))).tolist()
    piles = tuple(tuple(rng.permutation(p[:-1]).tolist()) + p[-1:] for p in piles)
    return world(loc, piles, theirs, step_count, deck), piles, theirs


def audit(folder, count, full, seed):
    """Compare a frozen bank with the engine. Any difference is an error.

    Random worlds test 12 random actions each. The full check covers all hands
    with every accepted action, the best stock draw and the 8 closest rivals.
    """
    from scripts.strategy_hidden_exact import acceptable, kind, solve

    manifest = json.loads((folder / "manifest.json").read_text())
    from scripts.strategy_bench import read

    key = read(folder / "key.npz", manifest["key"])
    locs = read(folder / "positions.npz", manifest["positions"])["loc"].reshape(-1, 2, 60)
    rng = np.random.default_rng(seed)
    groups = np.char.add(np.char.add(key["grade"], "_"), key["slot"])
    names = np.unique(groups)
    tally = dict(worlds=0, actions=0, passive_pairs=0, full_pairs=0, full_worlds=0)

    def equal(loc, chosen, theirs=None):
        state, piles, theirs = random_world(loc, rng, theirs=theirs)
        fast = solve(loc, piles=piles, hands=[theirs])
        ids, low, high = referee(state, chosen)
        at = np.searchsorted(fast.actions, ids)
        np.testing.assert_array_equal(ids, np.sort(chosen))
        np.testing.assert_array_equal(fast.actions[at], ids)
        np.testing.assert_array_equal(low, fast.low[at, 0])
        np.testing.assert_array_equal(high, fast.high[at, 0])
        return low, high

    for name in names:
        for i in rng.choice(np.flatnonzero(groups == name), count, replace=False):
            passive = []
            for loc in locs[i]:
                legal = solve(loc, hands=[random_world(loc, rng)[2]]).actions
                low, _ = equal(loc, rng.choice(legal, 12, replace=False))
                tally["worlds"] += 1
                tally["actions"] += len(low)
                passive.append(passive_values(random_world(loc, rng)[0])[1])
            np.testing.assert_array_equal(*passive)
            tally["passive_pairs"] += 1
        print(name, tally, flush=True)
    # Re-derive labels from the engine for every hand, with one buried order each.
    for name in ("A_switch", "B_switch"):
        for i in rng.choice(np.flatnonzero(groups == name), full, replace=False):
            for side, loc in enumerate(locs[i]):
                bound = solve(loc)
                keep = key["good"][i, side][bound.actions]
                stock = bound.actions % 6 == 0
                keep[np.where(stock, bound.low.mean(1), -np.inf).argmax()] = True
                keep[np.argsort(-np.where(keep, -np.inf, bound.high.mean(1)))[:8]] = True
                bound = bound._replace(
                    actions=bound.actions[keep], low=bound.low[keep], high=bound.high[keep]
                )
                rows = [equal(loc, bound.actions, h) for h in bound.hands]
                low, high = (np.stack(x, 1) for x in zip(*rows, strict=True))
                if (low < bound.low).any() or (high > bound.high).any():
                    raise ValueError("A buried order escapes the bound")
                weights = None if key["grade"][i] == "A" else np.ones(len(rows))
                good = acceptable(low, high, weights)
                if kind(bound, good) != key["kinds"][i, side]:
                    raise ValueError("Engine reaches another answer")
                if not key["good"][i, side][bound.actions[good]].all():
                    raise ValueError("Engine accepts an action the key rejects")
                tally["full_worlds"] += len(rows)
                tally["actions"] += low.size
            tally["full_pairs"] += 1
            print(name, tally, flush=True)
    return tally


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--full", type=int, default=1)
    parser.add_argument("--seed", type=int, default=73601)
    args = parser.parse_args()
    tally = audit(args.folder, args.count, args.full, args.seed)
    tally["bank"] = json.loads((args.folder / "manifest.json").read_text())
    (args.folder / "audit.json").write_text(json.dumps(tally, indent=2) + "\n")


if __name__ == "__main__":
    main()
