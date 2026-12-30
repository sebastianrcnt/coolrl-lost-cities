"""Reachable last-card stress tests for classic Lost Cities, separate from V4 games.

Use python -m scripts.strategy_fixtures in the CPU container from strategy_data.sh.
Templates are balanced across ordered pairs of colors. In each pair of matched
worlds, the deal, hand, turn, opponent actions and legal mask are identical. Only
the decision to play vs discard one earlier card changes. The first two rounds
end tied at zero; no previous-round score or hidden card information is injected.
"""

import argparse
import csv
import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.match import match_legal_action_mask, match_reset_from, match_step
from lost_cities_jax.native import load_native
from scripts.strategy_data import LAMBDAS, UPDATES, check_native, infer, predict_all, public_rows
from scripts.strategy_exact import evaluate


@jax.jit
def _replay(orders, moves):
    def run(deck, actions):
        env = match_reset_from(jnp.stack([jnp.arange(60), jnp.arange(60), deck]), jnp.zeros(3))

        def apply(state, a):
            ok = (a >= 0) & (a < 96) & match_legal_action_mask(state)[a]
            return match_step(state, a)[0], ok

        return jax.lax.scan(apply, env, jnp.concatenate([jnp.full(88, 6), actions]))

    env, valid = jax.vmap(run)(orders, moves)
    return public_rows(env, include_obs=True)[0], valid.all()


def replay(deck_orders, moves):
    """P0 leads each round. Two scoreless deals, then explicit [B,60] decks and [B,43] moves."""
    if moves.shape != (len(deck_orders), 43) or not np.all(np.sort(deck_orders) == np.arange(60)):
        raise ValueError("Expected complete deals and exactly 43 final-round plies")
    rows, valid = _replay(deck_orders, moves)
    rows = {k: np.asarray(v) for k, v in rows.items()}
    if (
        not valid
        or not (
            (rows["step"] == 43)
            & (rows["deck_remaining"] == 1)
            & (rows["round"] == 2)
            & (rows["carry"] == 0)
        ).all()
    ):
        raise ValueError("Illegal fixture trajectory")
    return rows


def _recipe(name, a, b, rng):
    """Return earlier own plays, final key cards and the target card ID."""
    # In local color coordinates 0..2 are wagers; ID 3 is rank 2.
    a *= 12
    b *= 12
    if name == "eight":
        return [*range(a + 3, a + 11), b + 3], [a + 11, b + 11], a + 11
    if name in ("bonus20", "bonus27"):
        # The 9 is worth 9 or 29 against another color worth 2*10 or 3*9.
        bets = [b] if name == "bonus20" else [b, b + 1]
        other = b + (11 if name == "bonus20" else 10)
        return [*range(a + 3, a + 10), *bets, b + 3], [a + 10, other], a + 10
    if name == "bonus":
        return [*range(a + 3, a + 10), b + 3], [a + 10, b + 11], a + 10
    if name == "multiplier":
        x = int(rng.integers(5, 10))
        y = int(rng.integers(x + 1, min(2 * x, 11)))
        return [a, a + 3, b + 3], [a + x + 1, b + y + 1], a + x + 1
    if name == "open":
        card = a + int(rng.integers(5, 12))
        return [a + 3], [card, b + 11], card
    if name == "rank":
        low, high = sorted(rng.choice(np.arange(4, 12), 2, replace=False).tolist())
        return [a + 3, b + 3], [a + high, a + low], a + high
    if name == "repeat_wager":
        return [a], [a + 1, b + 11], a + 1
    raise ValueError(name)


def _fifo(stream, plays, n):
    """Always use the oldest card in hand and take stock."""
    return [12 * sum(x < stream[i] for x in stream[i : i + 8]) + 6 * (i >= plays) for i in range(n)]


def _deal(name, a, b, rng):
    plays, key, target = _recipe(name, a, b, rng)
    filler = [i for i in range(60) if i // 12 not in (a, b)]
    hand = key + rng.choice(filler, 6, replace=False).tolist()
    # Cover any changed discard with a later A discard. Its final top
    # stays the same, and taking from the pile remains equally legal.
    cover = next(i for i in range(12 * a, 12 * a + 12) if i not in plays + key)
    free = [i for i in range(60) if i not in plays + hand + [cover]]
    rng.shuffle(free)
    rest = free[:31]
    mine = plays + [cover] + free[31:] + hand
    # A sorted prefix of opponent plays obeys all color and rank constraints.
    k = int(rng.integers(8, 18))
    rest[:k] = sorted(rest[:k])
    deck = rest[:8] + mine[:8]
    deck.extend(itertools.chain.from_iterable(zip(rest[8:29], mine[8:], strict=True)))
    deck.extend(rest[29:])
    actions = [0] * 43
    actions[::2] = _fifo(rest, k, 22)
    actions[1::2] = _fifo(mine, len(plays), 21)
    if name in ("multiplier", "bonus", "open", "eight", "bonus20", "bonus27"):
        control = actions.copy()
        control[1] += 6
        yield name + "_off", deck, control, target
        yield name + "_on", deck, actions, target
    else:
        yield name, deck, actions, target


def bank(seed=2026123002, variants=8, *, bonus_controls=False):
    rng = np.random.default_rng(seed)
    extra = ("bonus20", "bonus27") if bonus_controls else ()
    cases = [
        case
        for name in ("multiplier", "bonus", "open", "rank", "repeat_wager", *extra)
        for a, b in itertools.permutations(range(5), 2)
        for _ in range(variants)
        for case in _deal(name, a, b, rng)
    ]
    labels, decks, actions, targets = map(np.asarray, zip(*cases, strict=True))
    data = replay(decks, actions)
    data["template"] = labels
    hit = data["hand"] == targets[:, None]
    if not (hit.sum(1) == 1).all():
        raise ValueError("Missing target card")
    data["target"] = 12 * hit.argmax(1)
    for name in ("multiplier", "bonus", "open", *extra):
        for key in ("hand", "mask", "discard", "target"):
            np.testing.assert_array_equal(
                data[key][labels == name + "_off"], data[key][labels == name + "_on"]
            )
    return data


def score(data, prob, model, end_prob=None):
    """Only compare match-ending moves. A pile pickup is an abstention."""
    prob = np.asarray(prob, dtype=np.float64)
    labels = data["template"]
    target = prob[np.arange(len(prob)), data["target"]]
    end = prob[:, ::6].sum(axis=1)
    if end_prob is None:
        if (end == 0).any():
            raise ValueError("Recompute ending-only probabilities from logits")
        end_prob = np.zeros_like(prob)
        end_prob[:, ::6] = prob[:, ::6] / end[:, None]
    conditional = end_prob[np.arange(len(prob)), data["target"]].astype(float)
    for name in np.unique(labels):
        idx = labels == name
        sub = {key: a[idx] for key, a in data.items()}
        metrics = {r["test"]: r for r in evaluate(sub, prob[idx])}["final_end"]
        expected = None
        both = None
        forced = None
        if name.endswith("_on"):
            ctrl = labels == name.replace("_on", "_off")
            # Among decisions that close, did a single earlier play shift
            # probability to the newly best card? Use the same pair weights.
            expected = float(np.mean(conditional[idx] - conditional[ctrl]))
            if name == "open_on":
                acceptable = np.broadcast_to(np.arange(96) % 12 == 6, (idx.sum(), 96))
            else:
                # The other previously opened color has exactly one candidate.
                length = np.take_along_axis(data["length"][ctrl], sub["hand"] // 12, axis=1)
                other = (length > 0) & (np.arange(8) != sub["target"][:, None] // 12)
                if not (other.sum(1) == 1).all():
                    raise ValueError("Ambiguous control target")
                acceptable = np.arange(96) == 12 * other.argmax(1)[:, None]

            def solve_pair(greedy):
                correct = acceptable[np.arange(idx.sum()), greedy[ctrl]]
                return float(np.mean(correct & (greedy[idx] == sub["target"])))

            if model != "uniform":
                both = solve_pair(prob.argmax(1))
                forced = solve_pair(end_prob.argmax(1))
        yield dict(
            model=model,
            template=name,
            positions=metrics["positions"],
            p_end=metrics["scored_mass"],
            zero_end_rows=int((end[idx] == 0).sum()),
            p_best_end=metrics["scored_mass"] - metrics["mistake_mass"],
            loss_given_end=metrics["conditional_points"],
            p_target_given_end=float(target[idx].sum() / end[idx].sum())
            if end[idx].sum()
            else None,
            paired_target_shift=expected,
            both_top1_correct=both,
            both_top1_among_ends=forced,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/strategy-d/fixtures"))
    parser.add_argument("--checkpoints", type=Path, default=Path("runs/tmp/pured"))
    parser.add_argument("--lambdas", type=int, nargs="+", choices=LAMBDAS, default=LAMBDAS)
    parser.add_argument("--updates", type=int, nargs="+", choices=UPDATES, default=UPDATES)
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    args.root.mkdir(parents=True, exist_ok=True)
    data = bank()
    np.savez_compressed(args.root / "positions.npz", **data)
    infer(args.root, args.checkpoints, args.lambdas, args.updates)
    mask = data["mask"]
    rows = list(score(data, mask / mask.sum(1, keepdims=True), "uniform"))
    rows.extend(score(data, np.eye(96)[data["action"]], "v4"))
    # On extreme logits the policy can round all deck draws to zero in FP32.
    # Apply the restriction before softmax for the conditional exercises.
    restricted = dict(data, mask=mask & (np.arange(96) % 6 == 0))
    for lam, update in itertools.product(args.lambdas, args.updates):
        model = f"d{lam}-{update}"
        path = args.checkpoints / f"d{lam}" / (
            "state.bin" if update == 1000 else f"state.bin.update{update}"
        )
        net, _ = load_native(path)
        end_prob = predict_all(net, restricted)
        check_native(path.read_bytes(), restricted, end_prob)
        np.save(args.root / f"{model}-end.npy", end_prob)
        rows.extend(score(data, np.load(args.root / f"{model}.npy"), model, end_prob))
    with (args.root / "fixtures.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
