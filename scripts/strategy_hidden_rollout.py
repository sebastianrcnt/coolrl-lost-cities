"""Do worst-case answers also pay against actual policies?

For both sides of every switch pair, play the best secured stop and the best
secured extension against a given opponent over all 45 hidden hands. I follow
the fixed plan behind the lower bound. The opponent samples from its policy and
sees only its own observation. Buried and deck orders are random and shared by
the two actions. This describes particular opponents and defines no answers.
"""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.match import MatchState
from scripts.strategy_hidden import GRADES
from scripts.strategy_hidden_check import apply, best_stock, masks, pick, random_world
from scripts.strategy_hidden_exact import solve
from scripts.strategy_hidden_report import load


def seen_by_opponent(states):
    n = len(states.done)
    env = MatchState(
        round=states,
        deck_orders=np.tile(np.arange(60, dtype=np.int8), (n, 3, 1)),
        coin_flips=np.zeros((n, 3), np.int8),
        round_idx=np.full(n, 2, np.int32),
        carry=np.zeros((n, 2), np.int32),
        done=np.zeros(n, bool),
    )
    obs = jax.jit(jax.vmap(op.match_observation))(env, np.ones(n, np.int32))
    return dict(obs=np.asarray(obs), carry=np.zeros(n, np.int32), mask=masks(states))


def respond(states, checkpoint, rng):
    if checkpoint is None:
        return np.asarray(jax.jit(jax.vmap(op.expert_v4_action))(states))
    from scripts.strategy_bench import infer

    prob, _ = infer(seen_by_opponent(states), checkpoint)
    total = prob.astype(float).cumsum(1)
    return (total < rng.random((len(prob), 1)) * total[:, -1:]).sum(1)


def rollout(states, actions, checkpoint, rng):
    """Final margin change, and whether the opponent's first reply took a pile."""
    states, margin = apply(states, actions)
    margin = np.array(margin, float)
    took = np.zeros(len(margin), bool)
    for turn in range(8):
        live = np.flatnonzero(~states.done)
        if not len(live):
            return margin, took
        nodes = pick(states, live)
        if (nodes.to_move == 1).all():
            move = respond(nodes, checkpoint, rng)
            if turn == 0:
                took[live] = move % 6 != 0
            nodes, value = apply(nodes, move)
        else:
            nodes, value = best_stock(nodes)
        margin[live] = value
        states = jax.tree.map(np.array, states)
        for whole, part in zip(jax.tree.leaves(states), jax.tree.leaves(nodes), strict=True):
            whole[live] = part
    raise ValueError("Unfinished rollout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--opponent", action="append", default=[], help="name=checkpoint")
    parser.add_argument("--seed", type=int, default=73701)
    args = parser.parse_args()
    key, rows = load(args.folder)
    pairs = np.flatnonzero(key["slot"] == "switch")
    worlds, stop, extend, view = [], [], [], []
    rng = np.random.default_rng(args.seed)
    for i in pairs:
        for side in (0, 1):
            loc = rows["loc"][2 * i + side]
            v = solve(loc)
            stock = v.actions % 6 == 0
            low = v.low.mean(1)
            choices = [v.actions[np.where(m, low, -np.inf).argmax()] for m in (stock, ~stock)]
            for h in v.hands:
                worlds.append(random_world(loc, rng, theirs=h)[0])
                stop.append(choices[0])
                extend.append(choices[1])
                view.append((i, side))
    states = jax.tree.map(lambda *x: np.stack(x), *worlds)
    view = np.array(view)
    opponents = {"v4": None} | {k: Path(p) for k, p in (x.split("=", 1) for x in args.opponent)}
    out = []
    for name, checkpoint in opponents.items():
        a, _ = rollout(states, stop, checkpoint, rng)
        b, took = rollout(states, extend, checkpoint, rng)
        diff, took = (x.reshape(-1, 45).mean(1) for x in (a - b, took))
        ids = view[::45]
        for grade in GRADES:
            for kind in ("stop", "extend"):
                idx = (key["grade"][ids[:, 0]] == grade) & (
                    key["kinds"][ids[:, 0], ids[:, 1]] == kind
                )
                sign = 1 if kind == "stop" else -1
                out.append(
                    dict(
                        opponent=name,
                        grade=grade,
                        answer=kind,
                        views=int(idx.sum()),
                        answer_minus_other=round(float(sign * diff[idx].mean()), 4),
                        views_answer_ahead=int((sign * diff[idx] > 0).sum()),
                        opponent_prolongs=round(float(took[idx].mean()), 4),
                    )
                )
                print(out[-1], flush=True)
    with (args.folder / "rollout.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, out[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
