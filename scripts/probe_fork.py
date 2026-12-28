"""Reproduce StockFork.lean, measuring the two policies at one clock.

The opponent's last draw source differs. Compare probability of placing
an eight (not discarding it), including any draw, and the guaranteed-score
regret lower bounds. Color permutations are not independent samples.
"""

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from probe_open_witness import card_rank, decks, hands, legal, logits, prefix

from lost_cities_jax.native import load_native


def pair(k):
    args = decks(k)
    a, av = prefix(*args, False)
    b, bv = prefix(*args, True)
    assert av.all() and bv.all()
    assert (a.round.draw_ptr == 57).all() and (b.round.draw_ptr == 56).all()
    assert (a.round.to_move == 1).all() and (b.round.to_move == 1).all()
    assert (hands(a) == hands(b)).all() and (legal(a) == legal(b)).all()
    for field in ("step_count", "col_len", "col_top", "col_hs"):
        assert (getattr(a.round, field) == getattr(b.round, field)).all()
    assert ((a.round.col_len[:, 1] > 0).sum(1) == k).all()
    assert (a.round.step_count == 41).all()
    return a, b


@jax.jit
def measure(net, a, b):
    p = logits(a, net)
    q = logits(b, net)
    moves = j.arange(96)
    card = hands(a)[:, moves // 12]
    r = card_rank(card)
    put = moves % 12 < 6
    pile = moves % 6 != 0
    eight = put & (r == 8)
    allowed3 = pile & eight
    allowed4 = pile & put & ((r == 7) | (r == 0))
    rows = j.arange(len(p))
    both = allowed3[rows, p.argmax(1)] & allowed4[rows, q.argmax(1)]
    return j.stack(
        [
            (p * eight).sum(1),
            (q * eight).sum(1),
            (p * allowed3).sum(1),
            (q * allowed4).sum(1),
            both,
            j.abs(p - q).sum(1) / 2,
        ]
    )


def run(config):
    nets = {"v4": None}
    for name, (file, u) in config["models"].items():
        nets[name], step = load_native(Path(file))
        assert step == 128 * u
    for k in range(5):
        a, b = pair(k)
        for name, net in nets.items():
            raw = np.asarray(measure(net, a, b), dtype=float)
            assert np.isfinite(raw).all() and (raw >= 0).all() and (raw <= 1.00001).all()
            p, q, first, second, both, tv = raw.mean(axis=1)
            yield dict(
                k=k,
                name=name,
                n=raw.shape[1],
                place8_d3=p,
                place8_d4=q,
                necessary_d3=first,
                necessary_d4=second,
                greedy_both=both,
                variation=tv,
                loss3_lower=max(0.0, 1 - first),
                loss4_lower=max(7 * q, 1 - second),
            )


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
