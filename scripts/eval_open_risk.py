"""Cohort counts by opening rank and order in native PPO self-play."""

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from probe_open_witness import hands, card_rank
from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native
from lost_cities_jax.types import LOC_P0_BOARD


@jax.jit
def roll(net, initial, key):
    n = len(initial.done)
    rows = j.arange(n)

    def step(carry):
        t, env, books, totals, err = carry
        b = env.round
        seat = b.to_move.astype(j.int32)
        mask = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, seat)
        action = jax.random.categorical(
            jax.random.fold_in(key, t), op.policy_logits(net, obs, mask)
        )
        card = hands(env)[rows, action // 12]
        color = card // 12
        cols = b.col_len[rows, seat]
        first = (~env.done) & (action % 12 < 6) & (cols[rows, color] == 0)
        data = j.stack([1 + (cols > 0).sum(1), card_rank(card), 60 - b.draw_ptr], 1)
        books = books.at[rows, seat, color].set(
            j.where(first[:, None], data, books[rows, seat, color])
        )
        after, _, _, board = jax.vmap(op.match_step_with_round)(env, action)
        end = board.done & ~env.done
        score = jax.vmap(op.expedition_scores)(board)
        k, r, d = j.moveaxis(books, -1, 0)
        opened = k > 0
        used = (
            board.card_loc.reshape(-1, 1, 5, 12)
            == (LOC_P0_BOARD + j.arange(2))[None, :, None, None]
        )
        nine, ten = used[:, :, :, 10], used[:, :, :, 11]
        match8 = -12 + 9 * nine + 10 * ten
        err |= (
            end
            & (
                ((board.col_len > 0) != opened)
                | ((r == 8) & (match8 != score))
                | ((r >= 9) & (score >= 0))
            ).any((1, 2))
        ) | (~env.done & ~mask[rows, action])
        table = j.stack(
            [
                opened,
                score,
                score >= 0,
                score > 0,
                score < 0,
                (~nine) & (~ten),
                nine & (~ten),
                (~nine) & ten,
                nine & ten,
            ],
            -1,
        )
        time = (d <= 8).astype(j.int32) + (d <= 3)
        idx = (time * 5 + j.maximum(k - 1, 0)) * 11 + r
        totals = totals.at[idx].add(j.where((opened & end[:, None, None])[..., None], table, 0))
        return t + 1, after, j.where(end[:, None, None, None], 0, books), totals, err

    _, env, _, totals, err = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, j.zeros((n, 2, 5, 3), j.int32), j.zeros((165, 9), j.int32), j.zeros(n, bool)),
    )
    return totals, env.done.all() & ~err.any()


def run(cfg):
    for name in cfg["targets"]:
        path, u = cfg["models"][name]
        net, steps = load_native(Path(path))
        assert steps == u * 128
        counts = np.zeros((165, 9), dtype=np.int64)
        for i in range(cfg["reps"]):
            seed = cfg["seed"] + i * 2
            env, _ = op.paired_bank(seed, cfg["pairs"])
            totals, ok = roll(net, env, jax.random.PRNGKey(seed + 1))
            assert ok
            counts += np.asarray(totals)
        print(name, counts[:, 0].sum(), flush=True)
        for index, line in enumerate(counts):
            if line[0] == 0:
                continue
            bucket, rank = divmod(index, 11)
            time, k = divmod(bucket, 5)
            n, score, even, pos, neg, none, nine, ten, both = map(int, line)
            assert n == even + neg == none + nine + ten + both
            if rank == 8:
                assert score == 7 * both - 2 * ten - 3 * nine - 12 * none
            yield dict(
                model=name,
                deck=("9-44", "4-8", "1-3")[time],
                order=k + 1,
                rank=rank,
                n=n,
                points=score,
                nonnegative=even,
                positive=pos,
                negative=neg,
                neither=none,
                nine_only=nine,
                ten_only=ten,
                both=both,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    records = list(run(json.loads(a.config.read_text())))
    with a.output.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
