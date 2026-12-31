"""Paired early opening probe for F. No hidden cards enter the policy."""

import argparse
import csv
import hashlib
from itertools import combinations, product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.deep_sets import logits
from lost_cities_jax.match import match_reset_from, match_step, match_legal_action_mask
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.native import load_native

CHOICES = ("alone", "backed", "continue")


def fixtures(worlds=128, seed=123):
    """Swap the high card across the two suits in the entire deal."""
    rng = np.random.default_rng(seed)
    for a, b in combinations(range(5), 2):
        for low, high in product(range(3, 7), range(7, 11)):
            own, opp, _ = map(int, rng.permutation(sorted(set(range(5)) - {a, b})))
            wager = 12 * own
            reply = 12 * opp + 4
            first = [
                wager,
                wager + 5,
                wager + 6,
                wager + 7,
                wager + 11,
                12 * opp + 11,
                12 * b + low + 1,
                12 * b + high + 1,
            ]
            draw = 12 * a + low + 1
            pool = sorted(set(range(60)) - set(first) - {reply, draw})
            decks = []
            for _ in range(worlds):
                unknown = rng.permutation(pool).tolist()
                decks.append(first + [reply] + unknown[:7] + [draw] + unknown[7:])
            d = np.array(decks, dtype=np.int8)
            ha, hb = 12 * a + high + 1, 12 * b + high + 1
            swap = np.where(d == ha, hb, np.where(d == hb, ha, d))
            for alone, backed, deck in [(a, b, d), (b, a, swap)]:
                hand = sorted(deck[0, 1:8].tolist() + [draw])
                targets = [12 * alone + low + 1, 12 * backed + low + 1, wager + 5]
                acts = [12 * hand.index(t) for t in targets]
                info = dict(
                    alone_color=alone, backed_color=backed, low=low, high=high, own=own, opp=opp
                )
                yield info, deck, acts


def position(deck):
    def play(m, card):
        slot = ((m.round.card_loc == 1 + m.round.to_move) & (jnp.arange(60) < card)).sum()
        return match_step(m, slot * 12)[0]

    m = match_reset_from(jnp.tile(deck, (3, 1)), jnp.zeros(3))
    return play(play(m, deck[0]), deck[8])


def policy(weights, m):
    z = logits(weights, match_observation(m, m.round.to_move))
    return jnp.where(match_legal_action_mask(m), z, -jnp.inf)


def finish(weights, deck, action):
    m = match_step(position(deck), action)[0]

    def step(m):
        return match_step(m, jnp.argmax(policy(weights, m)))[0]

    final = jax.lax.while_loop(lambda m: m.round_idx == 0, step, m)
    return final.carry[0] - final.carry[1]


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--worlds", type=int, default=128)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    actor, _ = load_native(args.checkpoint)
    print(hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), flush=True)
    cases = list(fixtures(args.worlds))
    decks = np.stack([d for _, d, _ in cases])
    actions = np.array([a for _, _, a in cases])
    predict = jax.jit(jax.vmap(lambda d: jax.nn.softmax(policy(actor.weights, position(d)))))
    probs = np.asarray(predict(decks[:, 0]))
    rows = []
    for i, ((info, _, acts), p) in enumerate(zip(cases, probs, strict=True)):
        row = dict(pair=i // 2, **info, top=int(p.argmax()))
        for name, act in zip(CHOICES, acts, strict=True):
            row[name + "_action"] = act
            row[name + "_p"] = float(p[act])
        row["backed_any_p"] = row["backed_p"] + float(p[acts[1] + 12])
        rows.append(row)
    save(args.folder / "probabilities.csv", rows)
    run = jax.jit(jax.vmap(finish, in_axes=(None, 0, 0)))
    for i in range(0, len(rows), 4):
        batch = np.repeat(decks[i : i + 4, None], 3, axis=1).reshape(-1, 60)
        forced = np.repeat(actions[i : i + 4], args.worlds)
        scores = np.asarray(run(actor.weights, batch, forced)).reshape(4, 3, -1)
        for row, score in zip(rows[i : i + 4], scores, strict=True):
            for name, values in zip(CHOICES, score, strict=True):
                row[name + "_margin"] = float(values.mean())
            row["paired_sd"] = float(np.std(score[1] - score[0], ddof=1))
        print(i + 4, flush=True)
    save(args.folder / "results.csv", rows)


if __name__ == "__main__":
    main()
