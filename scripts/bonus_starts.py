"""Last-card positions for docs/plans/bonus-exposure.md, in pairs that differ in one earlier card.

``bonus``: the target is the seventh card of its expedition or the eighth. The other card is
worth more than the seventh and less than the eighth, so the best move changes.
``control``: the target is the fifth card or the sixth. The better card is the same in both, the
target in half of the pairs. In the other half the ranks and wagers are drawn as for bonus.
``balanced``: as bonus in a third of the pairs. In the others the same card is best as the seventh
and as the eighth, the target or the other one, so counting cards is not enough.
Positions that repeat a benchmark question, even in other colors, are replaced.

    python -m scripts.bonus_starts OUTPUT --kind bonus --seed 91111 --pairs 16384 --banks DIR
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from lost_cities_jax.match_ppo import replay_last_round
from scripts.strategy_fixtures import _fifo

COUNT = {
    "bonus": 7,
    "control": 5,
    "balanced": 7,
}  # own cards before the target in the "on" position
PLIES = 43
BONUS = 20


# Points by which the other card beats the target as the lower-numbered card (exclusive bounds).
FLIP, TARGET, OTHER = (0, BONUS), (-BONUS, 0), (BONUS, 2 * BONUS)
CYCLE = {"bonus": (FLIP,), "control": (TARGET, FLIP), "balanced": (FLIP, TARGET, OTHER)}


def combinations(low, high):
    """Target rank and wagers, other rank and wagers, grouped by the other color's wagers."""
    groups = [[] for _ in range(4)]
    for w, v in itertools.product(range(4), repeat=2):
        # Seven cards must fit below the target, in all kinds so that they share targets.
        for r, y in itertools.product(range(9 - w, 11), range(3, 11)):
            if low < y * (1 + v) - r * (1 + w) < high:
                groups[v].append((r, w, y, v))
    return [group for group in groups if group]


GROUPS = {case: combinations(*case) for case in (FLIP, TARGET, OTHER)}


def case_of(kind, pair):
    return CYCLE[kind][pair % len(CYCLE[kind])]


def recipe(kind, case, rng):
    """Wagers w and numbers below target rank r, then wagers v and rank y of the other color."""
    # The other color's wagers are uniform.
    groups = GROUPS[case]
    group = groups[int(rng.integers(len(groups)))]
    r, w, y, v = group[int(rng.integers(len(group)))]
    below = np.sort(rng.choice(np.arange(2, r), COUNT[kind] - w, replace=False))
    low = [int(rng.integers(2, y))] if v == 0 or rng.random() < 0.5 else []
    return w, below.tolist(), r, v, low, y


def deal(kind, case, rng):
    """A deck, the 43 plies with the edited card discarded or played, and the two key cards."""
    a, b = (12 * int(x) for x in rng.choice(5, 2, replace=False))
    w, below, r, v, low, y = recipe(kind, case, rng)
    ranks = np.arange(12)
    first = [a + i for i in range(w)] + [a + 1 + n for n in below]
    plays = first + [b + i for i in range(v)] + [b + 1 + n for n in low]
    key = [a + 1 + r, b + 1 + y]
    # Only a number is edited: a wager would also change the multiplier.
    edited = w + int(rng.integers(len(below)))
    filler = [i for i in range(60) if i // 12 not in (a // 12, b // 12)]
    hand = key + rng.choice(filler, 6, replace=False).tolist()
    # A later discard covers the edited card, so both positions show the same pile top.
    cover = int(rng.choice([a + i for i in ranks if a + i not in plays + key]))
    free = [i for i in range(60) if i not in plays + hand + [cover]]
    rng.shuffle(free)
    rest = free[:31]
    mine = plays + [cover] + free[31:] + hand
    k = int(rng.integers(8, 18))
    rest[:k] = sorted(rest[:k])
    deck = rest[:8] + mine[:8]
    deck.extend(itertools.chain.from_iterable(zip(rest[8:29], mine[8:], strict=True)))
    deck.extend(rest[29:])
    on = [0] * PLIES
    on[::2] = _fifo(rest, k, 22)
    on[1::2] = _fifo(mine, len(plays), 21)
    off = on.copy()
    off[2 * edited + 1] += 6
    return deck, off, on, key


def make(kind, pairs, seed):
    """Rows 2i and 2i+1 are the off and on positions of pair i."""
    rng = np.random.default_rng(seed)
    orders, moves, keys = [], [], []
    for i in range(pairs):
        deck, off, on, key = deal(kind, case_of(kind, i), rng)
        orders += [deck, deck]
        moves += [off, on]
        keys += [key, key]
    return dict(
        orders=np.array(orders, np.int8),
        moves=np.array(moves, np.int8),
        key=np.array(keys, np.int8),
    )


def views(data, size=4096):
    """Public rows like those of ``strategy_fixtures.replay``."""
    from scripts.strategy_data import public_rows

    parts = []
    for i in range(0, len(data["orders"]), size):
        env, legal = replay_last_round(
            data["orders"][i : i + size], data["moves"][i : i + size].astype(np.int32)
        )
        if not np.asarray(legal).all():
            raise ValueError("Illegal position")
        rows = public_rows(env, include_obs=True)[0]
        parts.append({k: np.asarray(x) for k, x in rows.items()})
    rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if not (
        (rows["step"] == PLIES)
        & (rows["deck_remaining"] == 1)
        & (rows["round"] == 2)
        & (rows["carry"] == 0)
    ).all():
        raise ValueError("Not a last-card position of the third round")
    return rows


def points(expeditions):
    """Classic score of cards per color, written from the rules and not from the engine."""
    total = 0
    for cards in expeditions:
        if cards:
            wagers = sum(c % 12 < 3 for c in cards)
            total += (sum(c % 12 - 1 for c in cards if c % 12 > 2) - 20) * (1 + wagers)
            total += BONUS * (len(cards) >= 8)
    return total


def best_ending(deck, moves):
    """Play the round in plain Python. Best target slots and score of taking the last card."""
    hands = [sorted(deck[:8]), sorted(deck[8:16])]
    own = [[[] for _ in range(5)] for _ in range(2)]
    at = 16
    for ply, move in enumerate(moves):
        seat = ply % 2
        if move % 6:
            raise ValueError("Only deck draws are expected")
        card = hands[seat].pop(move // 12)
        if move // 6 % 2 == 0:
            pile = own[seat][card // 12]
            if (
                pile
                and card % 12 > 2
                and pile[-1] >= card
                or pile
                and card % 12 < 3 < pile[-1] % 12
            ):
                raise ValueError("Illegal play")
            pile.append(card)
        hands[seat] = sorted([*hands[seat], deck[at]])
        at += 1
    if at != 59:
        raise ValueError("The deck should hold one card")
    seat, score = len(moves) % 2, {}
    before = points(own[seat])
    for slot, card in enumerate(hands[seat]):
        score[12 * slot + 6] = 0
        pile = own[seat][card // 12]
        top = pile[-1] if pile else None
        if top is None or card > top or (card % 12 < 3 and top % 12 < 3):
            pile.append(card)
            score[12 * slot] = points(own[seat]) - before
            pile.pop()
    return hands[seat], score


def check(kind, data, rows):
    """Compare every pair with the plain rules and return the correct action of each row."""
    answers = np.empty(len(rows["hand"]), np.int64)
    for i, (deck, moves, key) in enumerate(zip(data["orders"], data["moves"], data["key"])):
        if not np.array_equal(np.sort(deck), np.arange(60)):
            raise ValueError("Not a full deck")
        hand, score = best_ending(deck.tolist(), moves.tolist())
        if hand != rows["hand"][i].tolist():
            raise ValueError("Hands differ from the engine")
        legal = {int(a) for a in np.flatnonzero(rows["mask"][i]) if a % 6 == 0}
        top = max(score.values())
        best = [a for a, s in score.items() if s == top]
        if legal != set(score) or len(best) != 1 or best[0] % 12:
            raise ValueError("Legal or best endings differ from the plan")
        answers[i] = best[0]
        case = case_of(kind, i // 2)
        flips = case == FLIP and kind != "control"
        want = i % 2 if flips else int(case == TARGET)  # 1: the target card
        if hand[best[0] // 12] != key[1 - want]:
            raise ValueError("Wrong best card")
    off, on = slice(0, None, 2), slice(1, None, 2)
    for name in ("hand", "mask", "discard"):
        np.testing.assert_array_equal(rows[name][off], rows[name][on])
    changed = (rows["obs"][off] != rows["obs"][on]).any(1)
    if not changed.all():
        raise ValueError("The edited card is invisible")
    return answers


def canonical(obs):
    """Observations up to a recoloring, as bytes: sorted color rows, then the shared row."""
    from lost_cities_jax.colors import TOKENS, tokens

    out = []
    for i in range(0, len(obs), 4096):
        rows = np.round(np.asarray(tokens(obs[i : i + 4096]), np.float64), 4) + 0.0
        for row in rows.reshape(-1, TOKENS, rows.shape[-1]).astype(np.float32):
            out.append(b"".join([*sorted(map(bytes, row[:-1])), bytes(row[-1])]))
    return out


def known_views(folder):
    """Every view of the three question banks, up to a recoloring."""
    v1, rest = folder / "lc-v1/test/inputs.npz", folder / "one-sided"
    seen = set()
    for path in (v1, rest / "confirm/cases.npz", rest / "stay/cases.npz"):
        with np.load(path) as bank:
            seen |= set(canonical(bank["obs"]))
    return seen


def fresh(kind, pairs, seed, known):
    """Positions without any that a bank contains, and how many pairs were replaced."""
    data, replaced = make(kind, pairs, seed), 0
    while True:
        rows = views(data)
        same = np.array([view in known for view in canonical(rows["obs"])])
        bad = np.flatnonzero(same.reshape(-1, 2).any(1))
        if not len(bad):
            return data, rows, replaced
        replaced += len(bad)
        # The same pair number keeps the balance of the control kind.
        other = make(kind, pairs, seed + 1000 * replaced)
        for i in bad:
            for key in data:
                data[key][2 * i : 2 * i + 2] = other[key][2 * i : 2 * i + 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kind", choices=COUNT, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, default=16384)
    parser.add_argument("--banks", type=Path, default=Path("runs/tmp"))
    args = parser.parse_args()
    data, rows, replaced = fresh(args.kind, args.pairs, args.seed, known_views(args.banks))
    answer = check(args.kind, data, rows)
    own = set(canonical(rows["obs"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, answer=answer, **data)
    summary = dict(
        kind=args.kind,
        seed=args.seed,
        pairs=args.pairs,
        replaced=replaced,
        distinct_views=len(own),
        orders_sha256=hashlib.sha256(data["orders"].tobytes()).hexdigest(),
        moves_sha256=hashlib.sha256(data["moves"].tobytes()).hexdigest(),
    )
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
