"""Test a fixed hand (three investments and 6..10) at D=1..8.

All prefixes are legal. Opponent discards slot zero and draws stock.
The scripted policy is a positive control for the attainable score.
"""

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from probe_open_witness import card_rank, hands, logits, take
from probe_stock_switch import construct, replay

from lost_cities_jax.match import match_score
from lost_cities_jax.native import load_native

CEILING = (0, 0, 0, 7, 14, 28, 42, 60, 100)
SCHEDULES = (
    (),
    (),
    (),
    (8, 9, 10),
    (7, 8, 9, 10),
    (0, 7, 8, 9, 10),
    (0, 0, 7, 8, 9, 10),
    (0, 0, 6, 7, 8, 9, 10),
    (0, 0, 0, 6, 7, 8, 9, 10),
)


def bank(n, seed):
    rng = np.random.default_rng(seed)
    rows = [row for _ in range(n) for row in construct(rng, wagers=True)]
    deck, played, place, target = map(np.asarray, zip(*rows, strict=True))
    env, valid = replay(deck.astype(np.int8), played, place, target, width=8)
    assert valid
    expected = 12 * target[:, None] + np.r_[0:3, 7:12]
    np.testing.assert_array_equal(hands(env), expected)
    return env, j.asarray(target)


def roll(env, target, *, script=False, net=None, key=None, fix_six=False):
    stock = 60 - env.round.draw_ptr
    table = j.array([list(s) + [-1] * (8 - len(s)) for s in SCHEDULES])
    goal = j.array(CEILING)[stock]

    def play(carry, t):
        current, intact = carry
        rank = table[stock, t]
        cards = hands(current)
        wanted = (cards // 12 == target[:, None]) & (card_rank(cards) == rank[:, None])
        if script:
            source = j.where(stock > t + 1, current.round.pile_len.argmax(1) + 1, 0)
            action = j.where(rank < 0, 6, 12 * wanted.argmax(1) + source)
        else:
            p = logits(current, net)
            action = (
                p.argmax(1)
                if key is None
                else jax.random.categorical(jax.random.fold_in(key, t), j.log(p))
            )
        # Counterfactual after the three correct investment and pile moves.
        card = cards[j.arange(len(action)), action // 12]
        choice = j.where(action % 12 < 6, card_rank(card), -1)
        fourth = (stock == 8) & (t == 3) & intact
        if fix_six:
            source = j.where(action % 6 == 0, current.round.pile_len.argmax(1) + 1, action % 6)
            action = j.where(fourth, 12 * wanted.argmax(1) + source, action)
        other, ok = take(current, action)
        after, valid = take(other, j.full_like(action, 6))
        # D=8 requires exactly three investments and 6..10. Classify
        # the first departure, giving the wrong card precedence over draw.
        right = (action % 12 < 6) & wanted[j.arange(len(action)), action // 12]
        issue = j.where(~right, 1, j.where((t < 7) & (action % 6 == 0), 2, 0))
        return (after, intact & (issue == 0)), (
            (ok | current.done) & (valid | other.done),
            issue,
            j.where(fourth, choice, -2),
        )

    (end, _), (valid, issues, choices) = jax.lax.scan(
        play, (env, j.ones_like(stock, dtype=bool)), j.arange(8)
    )
    gain = jax.vmap(match_score)(end)[:, 1] - 28
    full = (issues == 0).all(0)
    check = ((stock != 8) | (full == (gain == 100))).all()
    first = j.argmax(issues > 0, axis=0)
    kind = issues[first, j.arange(len(first))]
    return (
        gain,
        (gain <= goal).all() & valid.all() & end.done.all() & check,
        j.where(full, 0, first * 2 + kind),
        choices[3],
    )


@jax.jit
def control(env, target):
    gain, ok, _, _ = roll(env, target, script=True)
    return ok & (gain == j.array(CEILING)[60 - env.round.draw_ptr]).all()


@jax.jit
def evaluate(net, env, target, key):
    d = 60 - env.round.draw_ptr[:, None]
    best = j.array(CEILING)[d[:, 0]]
    p = logits(env, net)
    moves = j.arange(96)
    rank = card_rank(hands(env)[:, moves // 12])
    place = moves % 12 < 6
    pile = moves % 6 != 0
    right = j.where(d == 3, rank == 8, (rank == 0) | ((d == 4) & (rank == 7)))
    necessary = j.where(d <= 2, ~place, place & pile & right)
    greedy, a, greedy_issue, _ = roll(env, target, net=net)
    sampled, b, sample_issue, choices = roll(env, target, net=net, key=key)
    good = necessary[j.arange(len(p)), p.argmax(1)]
    stats = j.stack(
        [
            (p * necessary).sum(1),
            (p * (place & (rank == 0))).sum(1),
            (p * (place & (rank == 0) & pile)).sum(1),
            good,
            greedy,
            greedy == best,
            sampled,
            sampled == best,
        ],
        axis=1,
    )
    issues = j.stack([greedy_issue[7::8], sample_issue[7::8]])
    fixed, c, _, prior = roll(env, target, net=net, key=key, fix_six=True)
    checked = (prior == choices).all() & ((prior != -2) | (sampled == fixed)).all()
    six = j.stack([choices[7::8], sampled[7::8], fixed[7::8]])
    return stats, a & b & c & checked & ((greedy != best) | good).all(), issues, six


def run(config, n, seed, failures, counter):
    env, target = bank(n, seed)
    assert control(env, target)
    for name in ["v4", *config["models"]]:
        net = None
        if name != "v4":
            path, u = config["models"][name]
            net, step = load_native(Path(path))
            assert step == 128 * u
        out, ok, issues, six = evaluate(net, env, target, jax.random.PRNGKey(seed + 1))
        assert ok and np.isfinite(out).all()
        choice, base, corrected = np.asarray(six)
        for code in np.unique(choice):
            rows = choice == code
            counter.append(
                dict(
                    name=name,
                    choice=int(code),
                    n=int(rows.sum()),
                    base=base[rows].mean(),
                    corrected=corrected[rows].mean(),
                    exact=int((base[rows] == 100).sum()),
                    recovered=int((corrected[rows] == 100).sum()),
                )
            )
        for mode, codes in zip(("greedy", "sample"), np.asarray(issues), strict=True):
            for t, rank in enumerate(SCHEDULES[8]):
                failures.append(
                    dict(
                        name=name,
                        mode=mode,
                        turn=t + 1,
                        rank=rank,
                        n=n,
                        card=int((codes == 2 * t + 1).sum()),
                        draw=int((codes == 2 * t + 2).sum()),
                        intact=int(((codes == 0) | (codes > 2 * t + 2)).sum()),
                    )
                )
        fields = (
            "necessary",
            "investment",
            "investment_pile",
            "greedy_first",
            "greedy_gain",
            "greedy_exact",
            "sample_gain",
            "sample_exact",
        )
        for d, values in enumerate(np.asarray(out, float).reshape(n, 8, -1).mean(0), 1):
            yield dict(
                name=name,
                seed=seed,
                n=n,
                stock=d,
                ceiling=CEILING[d],
                **dict(zip(fields, values, strict=True)),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--seed", type=int, default=578202)
    a = p.parse_args()
    failures, counter = [], []
    records = list(run(json.loads(a.config.read_text()), a.count, a.seed, failures, counter))
    with a.output.with_name(a.output.stem + "_six.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=counter[0])
        writer.writeheader()
        writer.writerows(counter)
    with a.output.with_name(a.output.stem + "_steps.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=failures[0])
        writer.writeheader()
        writer.writerows(failures)
    with a.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
