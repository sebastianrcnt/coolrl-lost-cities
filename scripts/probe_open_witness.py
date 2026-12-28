"""Replay the Lean D=3 witnesses and sum complete 8-9-10 policy paths.

The opponent discards sorted slot zero and draws stock. Enumerate the first
two pile sources, all first eights and every legal draw on the third play.
All 120 color permutations have equal weight. No sampled actions.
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

from lost_cities_jax import opponents as op
from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.match import match_reset_from, match_step
from lost_cities_jax.native import load_native


def decks(k):
    source = Path("formal/LostCities/OpenWitness.lean").read_text()
    order = np.array(
        [
            int(c)
            for c in re.findall(r"\d+", source.split("def order : List Card :=")[1].split("]")[0])
        ]
    )
    assert sorted(order) == list(range(60))
    # Translate the fixed Lean slot ledger to the JAX engine's re-sorted hand.
    hands = order[:16].reshape(2, 8).copy()
    cards = []
    for t in range(41):
        place = t % 2 == 1 and t // 6 < k
        slot = 4 + t // 6 if place else 7
        cards.append((hands[t % 2, slot], place))
        hands[t % 2, slot] = order[16 + t]
    perms = np.array(list(itertools.permutations(range(5))))
    lookup = 12 * perms[:, np.arange(60) // 12] + np.arange(60) % 12
    played, place = zip(*cards, strict=True)
    return (
        j.asarray(lookup[:, order], j.int8),
        j.asarray(lookup[:, played]),
        j.asarray(place),
        j.asarray(perms[:, 0]),
    )


def card_rank(card):
    slot = card % 12
    return j.where(slot < 3, 0, slot - 1)


def hands(env):
    return jax.vmap(current_hand_sorted)(env.round)


def legal(env):
    return jax.vmap(op.match_legal_action_mask)(env)


def take(env, m):
    ok = legal(env)[j.arange(m.size), m]
    return jax.vmap(match_step)(env, j.where(ok, m, 6))[0], ok


def logits(env, net):
    mask = legal(env)
    if net is None:
        action = op.opponent_actions(env.round, mask, op.BOTS.index("expert4"))
        return jax.nn.one_hot(action, 96)
    who = env.round.to_move.astype(j.int32)
    obs = jax.vmap(op.match_observation)(env, who)
    return jax.nn.softmax(op.policy_logits(net, obs, mask), axis=-1)


@jax.jit
def prefix(order, played, place, target, longer):
    env = jax.vmap(lambda d: match_reset_from(j.tile(d, (3, 1)), j.zeros(3, j.int8)))(order)
    env = env._replace(round_idx=j.full_like(env.round_idx, 2))

    def advance(env, t):
        matches = hands(env) == played[:, t, None]
        m = 12 * j.argmax(matches, 1) + j.where(place[t], 0, 6)
        m += j.where(longer & (t == 40), target + 1, 0)
        env, ok = take(env, m)
        return env, ok & matches.any(1)

    return jax.lax.scan(advance, env, j.arange(41))


@jax.jit
def positions(order, played, place, target):
    env, good = prefix(order, played, place, target, False)
    # Independent engine check of the sufficient sequence with pile 0 twice.
    end = env
    valid = j.ones_like(target, dtype=bool)
    for r in (8, 9, 10):
        matches = hands(end) == (12 * target + r + 1)[:, None]
        end, ok = take(end, 12 * j.argmax(matches, 1) + (target + 1 if r < 10 else 0))
        valid &= ok & matches.any(1)
        if r < 10:
            end, ok = take(end, j.full_like(target, 6))
            valid &= ok
    return env, good.all() & valid.all() & end.done.all(), jax.vmap(op.match_score)(end)


@jax.jit
def paths(env, target):
    # 8 slots x 5 choices on the first pickup x 5 on the second.
    size = 200

    def repeat(x):
        return j.repeat(x, size, axis=0)

    b = jax.tree.map(repeat, env)
    z = j.arange(len(target) * size) % size
    slot = z // 25
    first = slot * 12 + 1 + (z // 5) % 5
    rows = j.arange(z.size)
    card = hands(b)[rows, slot]
    color = card // 12
    ok = card % 12 == 9
    canonical = ok & (color == repeat(target)) & (first % 6 == 1 + color)
    b, valid_step = take(b, first)
    ok &= valid_step
    b, valid_step = take(b, j.full_like(first, 6))
    ok &= valid_step
    find9 = hands(b) == (color * 12 + 10)[:, None]
    second = 12 * j.argmax(find9, 1) + 1 + z % 5
    c, valid_step = take(b, second)
    ok &= valid_step & find9.any(1)
    c, valid_step = take(c, j.full_like(first, 6))
    ok &= valid_step
    find10 = hands(c) == (color * 12 + 11)[:, None]
    ok &= find10.any(1)
    third = 12 * j.argmax(find10, 1)
    test, valid = take(c, third)
    scores = jax.vmap(op.match_score)(test)
    old = jax.vmap(op.match_score)(env)
    passed = (~ok | (valid & test.done & (scores[:, 1] == repeat(old[:, 1]) + 7))).all()
    return b, c, first, second, third, ok, canonical, passed


@jax.jit
def probe(net, env, target, branches):
    b, c, first, second, third, ok, canonical, _ = branches
    p = logits(env, net)
    q = logits(b, net)
    w = logits(c, net)
    rows = j.arange(ok.size)
    f = p[rows // 200, first]
    g = q[rows, second] * w[rows[:, None], third[:, None] + j.arange(6)].sum(1) * ok
    total = (f * g).reshape(-1, 200).sum(1)
    forced = (canonical * g).reshape(-1, 200).sum(1)
    moves = j.arange(96)
    cards = hands(env)[:, moves // 12]
    rank = card_rank(cards)
    place = moves % 12 < 6
    pile = moves % 6 != 0
    two = j.where(rank == 0, -20, j.where(rank == 10, -10, rank - 10))
    three = j.where(rank == 0, -2, j.where(rank == 10, -10, j.where(rank == 9, -1, rank - 1)))
    cap = j.where(place, j.where(pile, three, two), 0)
    effective = place & pile & (rank == 8)
    target8 = effective & (cards // 12 == target[:, None])

    def mass(mask):
        return (p * mask).sum(1)

    return j.stack(
        [
            mass(place),
            mass(pile),
            mass(effective),
            mass(target8),
            mass(target8 & (moves % 6 == target[:, None] + 1)),
            total,
            forced,
            mass(cap),
            mass(place & (rank == 7)),
            effective[j.arange(len(target)), p.argmax(1)],
        ]
    )


def run(cfg):
    nets = {"v4": None}
    for name, (file, u) in cfg["models"].items():
        nets[name], step = load_native(Path(file))
        assert step == u * 128
    for k in range(5):
        args = decks(k)
        target = args[-1]
        env, pass1, score = positions(*args)
        assert pass1 and (score[:, 0] == 0).all() and (score[:, 1] == 7 * (k + 1)).all()
        assert (env.round.draw_ptr == 57).all() and (env.round.to_move == 1).all()
        assert ((env.round.col_len[:, 1] > 0).sum(1) == k).all()
        branches = paths(env, target)
        assert branches[-1]
        for name, net in nets.items():
            x = np.asarray(probe(net, env, target, branches), dtype=float)
            assert np.isfinite(x).all()
            assert (x[5] <= x[2] + 1e-5).all() and (x[6] <= 1.00001).all()
            a, b, c, d, e, f, g, h, i, jj = x.mean(1)
            yield dict(
                k=k,
                name=name,
                perms=len(target),
                open=a,
                pile=b,
                eight=c,
                target=d,
                demonstrated=e,
                complete=f,
                forced_first=g,
                score_cap=h,
                regret_floor=7 - h,
                seven=i,
                greedy_eight=jj,
                min_eight=x[2].min(),
                max_eight=x[2].max(),
            )
        print("verified k", k, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = list(run(json.loads(args.config.read_text())))
    with args.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
