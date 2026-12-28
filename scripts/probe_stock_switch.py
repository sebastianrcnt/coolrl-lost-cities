"""Paired legal decisions at 1, 2, 3 and 4 stock cards with fixed hands.

For each random construction replay all four prefixes from a fresh deal.
The first 0 to 3 discards move between stock and the bottom of piles.
The two hands, columns and five pile tops stay identical across the quartet.
The player to move holds 7,8,9,10 in the only unopened color. All four
other expeditions already end in 10. Opponent has no expeditions.
"""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from probe_open_witness import card_rank, hands, logits, take

from lost_cities_jax.match import match_reset_from
from lost_cities_jax.native import load_native


def construct(rng, *, wagers=False):
    colors = rng.permutation(5)
    target = colors[0]
    max_stock = 8 if wagers else 4
    ready = 12 * target + (np.r_[0:3, 7:12] if wagers else np.arange(8, 12))
    won = (12 * colors[1:, None] + np.arange(9, 12)).ravel()
    other = np.setdiff1d(np.arange(60), np.r_[ready, won])
    tail = rng.choice(other[other // 12 != target], size=8 - len(ready), replace=False)
    pool = np.setdiff1d(other, tail)
    count = 32 - max_stock
    while True:
        rng.shuffle(pool)
        if np.unique(pool[:count] // 12).size == 5:
            break
    base = pool[:count]
    extra = pool[count:31]
    final = [pool[31:39], np.r_[ready, tail]]
    moves = np.empty(count + 12, dtype=int)
    moves[:24:2] = won
    place = np.zeros(count + 12, dtype=bool)
    place[:24:2] = True
    moves[~place] = base
    for stock in range(1, max_stock + 1):
        prefix = np.r_[extra[stock - 1 :], moves]
        who = (np.arange(len(prefix)) + 1 + stock) % 2
        stream = [np.r_[prefix[who == p], final[p]] for p in (0, 1)]
        deck = np.empty(60, dtype=int)
        deck[:16] = np.r_[stream[0][:8], stream[1][:8]]
        for p in (0, 1):
            deck[16 + np.flatnonzero(who == p)] = stream[p][8:]
        deck[60 - stock :] = np.r_[extra[: stock - 1], pool[-1]]
        assert np.array_equal(np.sort(deck), np.arange(60))
        yield (
            deck,
            np.r_[np.full(stock - 1, -1), prefix],
            np.r_[np.zeros(max_stock - 1, bool), place],
            target,
        )


@partial(jax.jit, static_argnames=("width",))
def replay(deck, played, place, target, *, width=4):
    first = (played >= 0).sum(1) % 2 == 0
    env = jax.vmap(lambda d, p: match_reset_from(j.tile(d, (3, 1)), j.full(3, p, j.int8)))(
        deck, first
    )
    env = env._replace(round_idx=j.full_like(env.round_idx, 2))

    def step(env, t):
        live = played[:, t] >= 0
        hit = hands(env) == played[:, t, None]
        m = 12 * j.argmax(hit, 1) + j.where(place[:, t], 0, 6)
        end, valid = take(env, m)
        env = jax.tree.map(
            lambda a, b: j.where(live.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), end, env
        )
        return env, ~live | (hit.any(1) & valid)

    env, legal = jax.lax.scan(step, env, j.arange(43))
    b = env.round
    top = j.take_along_axis(b.pile, b.pile_len[:, :, None].astype(j.int32) - 1, axis=2)

    def same(a):
        q = a.reshape((-1, width) + a.shape[1:])
        return (q == q[:, :1]).all()

    valid = (
        legal.all()
        & (b.to_move == 1).all()
        & (60 - b.draw_ptr == 1 + j.arange(len(first)) % width).all()
        & (b.pile_len >= 1).all()
        & same(top)
        & same(hands(env))
        & same(hands(env._replace(round=b._replace(to_move=1 - b.to_move))))
        & same(b.col_len)
        & (b.col_len[:, 0] == 0).all()
        & (b.col_len[:, 1] == 3 * (j.arange(5) != target[:, None])).all()
    )
    return env, valid


@jax.jit
def measure(net, env):
    p = logits(env, net)
    moves = j.arange(96)
    cards = hands(env)[:, moves // 12]
    rank = card_rank(cards)
    place = moves % 12 < 6
    pile = moves % 6 != 0
    ok = j.where(
        env.round.draw_ptr[:, None] >= 58,
        ~place,
        place & pile & (rank == env.round.draw_ptr[:, None] - 49),
    )
    return j.stack(
        [
            (p * ok).sum(1),
            ok[j.arange(len(p)), p.argmax(1)],
            (p * place).sum(1),
            (p * (place & pile & (rank == 7))).sum(1),
            (p * (place & pile & (rank == 8))).sum(1),
        ],
        axis=1,
    )


def run(config, n, seed):
    rng = np.random.default_rng(seed)
    bank = [row for _ in range(n) for row in construct(rng)]
    deck, played, place, target = map(np.asarray, zip(*bank, strict=True))
    env, valid = replay(deck.astype(np.int8), played, place, target)
    assert valid
    for name in ["v4", *config["models"]]:
        net = None
        if name != "v4":
            file, u = config["models"][name]
            net, step = load_native(Path(file))
            assert step == 128 * u
        out = np.asarray(measure(net, env), dtype=float).reshape(n, 4, 5)
        assert np.isfinite(out).all()
        for stock, (necessary, greedy, opened, seven, eight) in enumerate(out.mean(0), 1):
            yield dict(
                name=name,
                seed=seed,
                n=n,
                stock=stock,
                necessary=necessary,
                greedy=greedy,
                opened=opened,
                seven_pile=seven,
                eight_pile=eight,
                all_four=out[:, :, 1].prod(1).mean(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--seed", type=int, default=125973)
    a = p.parse_args()
    records = list(run(json.loads(a.config.read_text()), a.count, a.seed))
    with a.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
