"""One pair where separate best and worst replies still leave a single answer.

It relies on the 400-ply cap of this implementation, so it is an existence
example and not a benchmark item. At ply 397 I have two placements left and the
opponent has one, whatever anyone draws. They cannot score with any card and I
hold nothing playable. The pile offers a 3 worth 3 points. Either all unseen
cards are worth 4-9 points to me, or none is worth anything.
"""

import numpy as np

from scripts.strategy_hidden_check import children, masks, reduce, world

A, B, C, D, E = (12 * c for c in range(5))


def card(color, rank):
    return color + rank + 1


def layout():
    """Return a dict of card lists for the side with useful unseen cards."""
    mine = [card(A, 10), card(B, 2), card(C, 2), card(D, 2), card(E, 10)]
    theirs = [card(A, 9), card(B, 10), card(C, 10), card(D, 10), card(E, 9)]
    points = [card(c, r) for c in (B, C, D) for r in range(4, 10)]
    dead = [A + i for i in range(10)] + [E + i for i in range(10)]
    hand = [A, A + 1, A + 2, A + 3, A + 4, E, E + 1, E + 2]
    # x, y are my loop cards and u, v theirs. The rest of each pile stays put.
    loop = dict(x=A, y=E + 3, u=C, v=D)
    cover = [A + 5, E + 3, C + 1, D + 1, card(B, 3)]
    unseen = points[::2] + points[1:4:2]
    spare = [x for x in dead + [B, B + 1, B + 2, C + 2, D + 2] if x not in hand + cover]
    swap = spare[:11]
    buried = spare[11:] + [x for x in points if x not in unseen] + [card(C, 3), card(D, 3)]
    return dict(
        mine=mine, theirs=theirs, hand=hand, unseen=unseen, swap=swap, buried=buried, **loop
    )


def history(useful):
    """A legal deck, coin flips and all 397 third-round moves. I sit in seat 1."""
    k = layout()
    unseen, swap = (k["unseen"], k["swap"]) if useful else (k["swap"], k["unseen"])
    # Bottom cards first, then the tops needed when the loops start.
    piles = [*swap, *k["buried"], A + 5, k["y"], C + 1, D + 1, card(B, 3), k["v"]]
    queues = [k["theirs"] + piles[1::2], k["mine"] + piles[::2]]
    queues[0] += [k["u"], *unseen[:7]]
    queues[1] += k["hand"]
    deck = queues[0][:8] + queues[1][:8]
    for a, b in zip(queues[0][8:], queues[1][8:], strict=True):
        deck += [a, b]
    deck += unseen[7:]
    moves = []
    for i in range(20):
        for q in queues:
            slot = sum(x < q[i] for x in q[i : i + 8])
            moves.append(12 * slot + 6 * (i >= 5))
    hands = [set(q[20:]) for q in queues]
    swaps = [[k["u"], k["v"]], [k["x"], k["y"]]]
    for ply in range(40, 397):
        seat = ply % 2
        out, into = swaps[seat]
        slot = sorted(hands[seat]).index(out)
        moves.append(12 * slot + 6 + 1 + into // 12)
        hands[seat] ^= {out, into}
        swaps[seat].reverse()
    return deck, moves


def spread(loc, piles, theirs, deck):
    """(action, worst reply, best reply) when I finish with my best score."""
    import jax

    root = jax.tree.map(lambda x: np.asarray(x)[None], world(loc, piles, theirs, 397, deck))
    _, ids, first, _ = children(root, masks(root))
    parent, _, second, _ = children(first, masks(first))
    leaf, _, last, margin = children(second, masks(second))
    if not last.done.all():
        raise ValueError("The cap did not end the round")
    value = reduce(np.maximum, leaf, margin, len(parent))
    low = reduce(np.minimum, parent, value, len(ids))
    high = reduce(np.maximum, parent, value, len(ids))
    return ids, low, high


def view(useful):
    """Replay all three rounds and return the mover's public rows."""
    import jax

    import scripts.strategy_data  # noqa: F401  Load its constants outside the trace.
    from scripts.strategy_interventions import _replay_batch

    deck, moves = history(useful)
    decks = np.stack([np.arange(60), np.arange(60), deck])[None]
    path = np.array([6] * 88 + moves)[None]
    rows, valid = jax.jit(_replay_batch)(decks, np.zeros((1, 3), int), path)
    if not valid or rows["step"][0] != 397 or rows["player"][0] != 1:
        raise ValueError("Illegal history")
    return {name: np.asarray(x)[0] for name, x in rows.items()}


def check(useful, samples=6, seed=0):
    """Return the public view and margin ranges over sampled hidden cards."""
    row = view(useful)
    loc = row["loc"]
    rng = np.random.default_rng(seed)
    hidden, known = np.flatnonzero(loc == 6), np.flatnonzero(loc == 5)
    piles = [
        [*np.flatnonzero((loc == 4) & (np.arange(60) // 12 == c))]
        + [*np.flatnonzero((loc == 3) & (np.arange(60) // 12 == c))]
        for c in range(5)
    ]
    out = []
    for _ in range(samples):
        cards = rng.permutation(hidden)
        n = 8 - len(known)
        ids, low, high = spread(loc, piles, [*known, *cards[:n]], cards[n:].tolist())
        out.append((low - row["margin"], high - row["margin"]))
    low, high = (np.stack(x, 1) for x in zip(*out, strict=True))
    return row, ids, low.min(1), high.max(1)


def main():
    for useful in (True, False):
        row, ids, low, high = check(useful)
        stock = ids % 6 == 0
        three = ids % 6 == 2
        print(
            dict(
                useful=useful,
                deck=int(row["deck_remaining"]),
                unseen=int((row["loc"] == 6).sum()),
                stock=(low[stock].min(), high[stock].max()),
                take_three=(low[three].min(), high[three].max()),
                other=(low[~stock & ~three].min(), high[~stock & ~three].max()),
            )
        )


if __name__ == "__main__":
    main()
