"""Replay the denial example and two indistinguishable opponent hands.

The controlled continuations implement two policies and two replies, not an
estimate of the frequency of the two hidden deals in the real game.
"""

import argparse
import csv
import itertools
import json
import re
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from probe_open_witness import hands, legal, logits, take
from lost_cities_jax import opponents as op
from lost_cities_jax.match import match_reset_from, match_score
from lost_cities_jax.native import load_native


def deals():
    source = Path("formal/LostCities/DenialWitness.lean").read_text()
    deck = np.array(
        [
            int(c)
            for c in re.findall(r"\d+", source.split("def order : List Card :=")[1].split("]")[0])
        ]
    )
    assert sorted(deck) == list(range(60))
    weak = deck.copy()
    weak[[14, 15, 58, 59]] = weak[[58, 59, 14, 15]]
    assert weak[58:].tolist() == [22, 23]
    ledger = deck[:16].reshape(2, 8).copy()
    moves = []
    for t in range(42):
        slot = 5 if t in (0, 3) else 0
        moves.append(ledger[t % 2, slot])
        ledger[t % 2, slot] = deck[16 + t]
    colors = np.array(list(itertools.permutations(range(5))))
    lookup = 12 * colors[:, np.arange(60) // 12] + np.arange(60) % 12
    return tuple(
        j.asarray(x, j.int8)
        for x in (lookup[:, deck], lookup[:, weak], lookup[:, moves], colors[:, 0], colors[:, 1])
    )


@jax.jit
def replay(deck, moves):
    env = jax.vmap(lambda d: match_reset_from(j.tile(d, (3, 1)), j.zeros(3, j.int8)))(deck)
    env = env._replace(round_idx=j.full_like(env.round_idx, 2))

    def step(env, t):
        hit = hands(env) == moves[:, t, None]
        act = 12 * j.argmax(hit, 1) + j.where((t == 0) | (t == 1) | (t == 3), 0, 6)
        nxt, ok = take(env, act)
        return nxt, ok & hit.any(1)

    return jax.lax.scan(step, env, j.arange(42))


def move(env, card, pile):
    match = hands(env) == card[:, None]
    draw = j.argmax(env.round.pile_len, axis=1) + 1 if pile else 0
    after, ok = take(env, 12 * match.argmax(1) + draw)
    assert ok.all() and match.any(1).all()
    return after


def verify(env, mine, theirs, strong):
    for slow in (False, True):
        pos = move(env, 12 * mine + (10 if slow else 11), slow)
        if strong:
            pos = move(pos, 12 * theirs + (10 if slow else 11), slow)
        else:
            pos, ok = take(pos, j.full_like(mine, 6))
            assert ok.all()
        if slow:
            pos = move(pos, 12 * mine + 11, False)
            if strong:
                pos = move(pos, 12 * theirs + 11, False)
        assert pos.done.all()
        expected = [7 if slow else -2, (14 if slow else -4) if strong else -24]
        assert (jax.vmap(match_score)(pos) == j.array(expected)).all()


def positions():
    deck, weak, moves, mine, theirs = deals()
    a, u = replay(deck, moves)
    b, v = replay(weak, moves)
    assert u.all() and v.all()
    for env in (a, b):
        assert (env.round.draw_ptr == 58).all() and (env.round.to_move == 0).all()
        assert (jax.vmap(match_score)(env) == j.array([-12, -24])).all()

    def obs(env):
        return jax.vmap(op.match_observation)(env, env.round.to_move.astype(j.int32))

    assert j.array_equal(obs(a), obs(b)) and j.array_equal(legal(a), legal(b))
    verify(a, mine, theirs, True)
    verify(b, mine, theirs, False)
    return a, b, mine


def run(config):
    a, b, mine = positions()
    moves = j.arange(96)
    cards = hands(a)[:, moves // 12]
    fast = (cards == (12 * mine + 11)[:, None]) & (moves % 12 == 0)
    slow = (cards == (12 * mine + 10)[:, None]) & (moves % 12 < 6) & (moves % 6 != 0)
    for name in ["v4", *config["targets"]]:
        net = None
        if name != "v4":
            file, u = config["models"][name]
            net, t = load_native(Path(file))
            assert t == 128 * u
        p = logits(a, net)
        assert j.array_equal(p, logits(b, net))

        def measure(mask):
            return float((p * mask).sum(1).mean())

        yield dict(
            name=name,
            n=len(p),
            fast=measure(fast),
            slow=measure(slow),
            other=measure(~fast & ~slow),
            take_stock=measure(moves % 6 == 0),
            greedy_fast=int(fast[j.arange(len(p)), p.argmax(1)].sum()),
            greedy_slow=int(slow[j.arange(len(p)), p.argmax(1)].sum()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    records = list(run(json.loads(args.config.read_text())))
    with args.dest.open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
