"""Paired opening and forced-finish probes with identical hands and action masks.

The eight cells share target suit, ordered target slots, four other cards,
playing seat and a 16-action mask. Opening contrasts are behavioral diagnostics.
On the last ply every legal action ends the match, giving an exact score test.
"""

import argparse
import csv
import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.bidi import MinimalActor
from lost_cities_jax.native import load_native
from scripts.strategy_data import LAMBDAS, UPDATES, predict_all, public_rows

# Four target cards: at most two investments can accompany 14 or 19 points,
# and at most one can accompany 26. Numeric subsets are uniform within a cell.
CELLS = ((14, 0), (14, 1), (14, 2), (19, 0), (19, 1), (19, 2), (26, 0), (26, 1))
RANKS = {
    (total, wagers): tuple(
        numbers
        for numbers in itertools.combinations(range(2, 11), 4 - wagers)
        if sum(numbers) == total
    )
    for total, wagers in CELLS
}
PAIRS = (
    ((14, 0), (26, 0)),
    ((14, 1), (26, 1)),
    ((14, 2), (19, 2)),
    ((14, 0), (14, 1)),
    ((19, 0), (19, 1)),
    ((26, 0), (26, 1)),
    ((14, 1), (14, 2)),
    ((19, 1), (19, 2)),
)


def blocks(seed, repeats):
    """Emit complete match decks, starter coins, scripted round-three card IDs."""
    rng = np.random.default_rng(seed)
    for _, suit, seat in itertools.product(range(repeats), range(5), range(2)):
        same = np.arange(12 * suit, 12 * suit + 12)
        off = rng.permutation(np.setdiff1d(np.arange(60), same))
        # Split 48 off-suit cards. Reserve the highest cards of randomly
        # selected colors so that all four still have legal plays at the end.
        ours, theirs, last = off[:25], np.sort(off[25:47]), off[47]
        rest = list(ours)
        held = []
        for color in ours[:4] // 12:
            card = max(x for x in rest if x // 12 == color)
            held.append(card)
            rest.remove(card)
        ours = np.r_[np.sort(rest), held]
        # Round 3: rival plays 22 and we play 21, all off suit, in ascending
        # order. The rival's final eight draws hide all remaining target cards.
        plays = np.empty(43, dtype=np.int8)
        plays[::2], plays[1::2] = theirs, ours[:21]
        opening_rival = rng.permutation(np.setdiff1d(off, held))[:8]
        second = rng.permutation(60)
        investments = rng.permutation(same[:3])
        for cell in CELLS:
            ranks = RANKS[cell][rng.integers(len(RANKS[cell]))]
            cards = np.r_[investments[: cell[1]], 12 * suit + 1 + np.array(ranks)]
            hand = np.r_[cards, held]
            deals = np.empty((3, 60), dtype=np.int8)
            initial = deals[0, :16].reshape(2, 8)
            initial[seat], initial[1 - seat] = hand, opening_rival
            deals[0, 16:] = np.setdiff1d(np.arange(60), initial)
            deals[1] = second
            final = deals[2, :16].reshape(2, 8)
            final[seat], final[1 - seat] = np.r_[cards, ours[:4]], theirs[:8]
            deals[2, 16:59:2] = np.r_[theirs[8:], np.setdiff1d(same, cards)]
            deals[2, 17:59:2] = ours[4:]
            deals[2, -1] = last
            yield deals, (seat, seat, 1 - seat), plays, suit


def terminal_values(state):
    """Final mover's score margin for all 16 legal actions, via actual rules."""

    def margin(action):
        after, reward, done, _ = op.match_step_with_round(state, action)
        seat = state.round.to_move
        return jnp.where(done & after.done, reward[seat] - reward[1 - seat], jnp.nan)

    return jax.vmap(margin)(jnp.arange(0, 96, 6))


@jax.jit
def replay(deals, coins, plays):
    initial = jax.vmap(op.match_reset_from)(deals, coins)

    def move(t, carry):
        env, valid = carry
        hand = jax.vmap(op.current_hand_sorted)(env.round)
        matches = hand == plays[:, jnp.maximum(0, t - 88), None]
        # Two scoreless rounds of discarding, then the explicit 43 plays.
        action = jnp.where(t < 88, 6, matches.argmax(1) * 12)
        legal = jax.vmap(op.match_legal_action_mask)(env)[jnp.arange(len(hand)), action]
        after, _, _, _ = jax.vmap(op.match_step_with_round)(env, action)
        return after, valid & legal.all() & ((t < 88) | matches.any(1).all())

    end, valid = jax.lax.fori_loop(0, 131, move, (initial, jnp.bool_(True)))
    return public_rows(initial)[0], public_rows(end)[0], jax.vmap(terminal_values)(end), valid


def positions(seed, repeats):
    decks, coins, plays, suit = map(np.asarray, zip(*blocks(seed, repeats), strict=True))
    if not np.all(np.sort(decks, axis=-1) == np.arange(60)):
        raise ValueError("Invalid deck")
    first, last, scores, valid = jax.device_get(replay(decks, coins, plays))
    if not valid or not np.isfinite(scores).all():
        raise ValueError("Illegal script or nonterminal final move")
    np.testing.assert_array_equal(first["hand"], last["hand"])
    expected = np.arange(96) % 6 == 0
    for rows in (first, last):
        if not np.all(rows["mask"] == expected):
            raise ValueError("Masks differ from 16 legal placements")
        np.testing.assert_array_equal(rows["player"], coins[:, 0])
    if not np.all((last["round"] == 2) & (last["step"] == 43) & (last["carry"] == 0)):
        raise ValueError("Wrong ending")
    regret = scores.max(1, keepdims=True) - scores
    target = last["hand"] // 12 == suit[:, None]
    if np.any(regret[:, ::2][target] < 10):
        raise ValueError("Expected at least a ten-point loss on every target opening")
    best = (regret == 0).reshape(-1, len(CELLS), 16)
    if not np.all(best == best[:, :1]):
        raise ValueError("Optimal moves changed within a matched block")
    return first, last, suit, regret


def measure(p, hand, suit, regret=None):
    """Metrics by matched block and cell, all probabilities unconditional."""
    target = hand // 12 == suit[:, None]
    wager = hand % 12 < 3
    play, discard = p[:, ::12], p[:, 6::12]
    metrics = {
        "open": (play * target).sum(1),
        "invest": (play * target * wager).sum(1),
        "discard": (discard * target).sum(1),
        # Any earlier same-suit slot is now blocked by playing this number.
        # Wagers never block other wagers. This is not always a mistake.
        "skip_lower": (play * target * ~wager * (target.cumsum(1) > 1)).sum(1),
    }
    if regret is not None:
        metrics["points_lost"] = (p[:, ::6] * regret).sum(1)
        metrics["suboptimal"] = (p[:, ::6] * (regret > 0)).sum(1)
    return {k: v.reshape(-1, len(CELLS)).astype(float) for k, v in metrics.items()}


def contrast(values):
    """Equal weighting by suit and seat, normal CI over independent deal blocks."""
    strata = values.reshape(-1, 5, 2)
    se = np.sqrt(strata.var(axis=0, ddof=1).mean() / values.size)
    return values.mean(), 1.96 * se


def terminal_summary(metrics):
    """How much can changing a dominated suit move mass off optimal actions?"""
    wrong = metrics["suboptimal"]
    spread, half = contrast(np.ptp(wrong, axis=1))
    return dict(
        blocks=len(wrong),
        open=metrics["open"].mean(),
        suboptimal=wrong.mean(),
        points_lost=metrics["points_lost"].mean(),
        optimal_span=spread,
        span_half95=half,
    )


def report(first, last, suit, regret, policies):
    """Emit grouped rows for one policy, including per-cell raw quantities."""
    for phase, data, p, loss in (
        ("start", first, policies[0], None),
        ("end", last, policies[1], regret),
    ):
        metrics = measure(p, data["hand"], suit, loss)
        for i, (total, wagers) in enumerate(CELLS):
            yield (
                "cells",
                dict(
                    phase=phase,
                    total=total,
                    wagers=wagers,
                    blocks=len(suit) // len(CELLS),
                    **{k: v[:, i].mean() for k, v in metrics.items()},
                ),
            )
        if phase == "end":
            yield "terminal", terminal_summary(metrics)
            continue
        for a, b in PAIRS:
            for key, values in metrics.items():
                d = values[:, CELLS.index(b)] - values[:, CELLS.index(a)]
                mean, half = contrast(d)
                yield (
                    "paired",
                    dict(
                        from_total=a[0],
                        from_wagers=a[1],
                        to_total=b[0],
                        to_wagers=b[1],
                        metric=key,
                        blocks=len(d),
                        delta=mean,
                        half95=half,
                    ),
                )


def predictors(views, root, lambdas, train_seed=0):
    yield ("uniform", "", ""), [r["mask"] / 16 for r in views]
    yield ("V4", "", ""), [np.eye(96)[r["action"]] for r in views]
    for lam, update in itertools.product(lambdas, UPDATES):
        file = "state.bin" if update == 1000 else f"state.bin.update{update}"
        path = root / f"d{lam}" / file
        net, step = load_native(path)
        with path.open("rb") as f:
            header = f.read(36)
        if (
            header[:8] != b"LCPPO00P"
            or int.from_bytes(header[32:36], "little") != train_seed
            or not isinstance(net, MinimalActor)
            or step != 128 * update
        ):
            raise ValueError(f"Unexpected Pure MLP checkpoint {path}")
        yield ("D", lam, update), [predict_all(net, rows) for rows in views]
        print(f"Scored λ={lam / 100:.2f} PPO{update}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/pured"))
    parser.add_argument("--output", type=Path, default=Path("runs/tmp/strategy-d/pairs"))
    parser.add_argument("--seed", type=int, default=2026123002)
    parser.add_argument("--train-seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=128, help="Per color and first seat")
    parser.add_argument("--lambdas", type=int, nargs="+", choices=LAMBDAS, default=LAMBDAS)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    jax.config.update("jax_default_matmul_precision", "highest")
    first, last, suit, regret = positions(args.seed, args.repeats)
    print(f"Replayed {len(suit)} matches, 131 moves each")
    tables = {"cells": [], "paired": [], "terminal": []}
    for model, policies in predictors((first, last), args.root, args.lambdas, args.train_seed):
        label, lam, update = model
        for table, row in report(first, last, suit, regret, policies):
            tables[table].append(dict(policy=label, lam=lam, update=update, **row))
    args.output.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with (args.output / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
