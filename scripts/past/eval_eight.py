"""Matched intervention on opening an expedition with an eight only."""

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from probe_open_witness import hands, card_rank
from summarize_finish import ci
from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native

MODES = ("raw", "all", "fifth", "first_four", "late_fifth")


@jax.jit
def play(net, initial, seats, key, mode):
    rows = j.arange(len(seats))
    actions = j.arange(96)

    def step(carry):
        t, env, book, counts, changed, bad = carry
        b = env.round
        actor = b.to_move.astype(j.int32)
        live = ~env.done
        own = live & (seats == actor)
        cols = b.col_len[rows, actor]
        mask = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, mask)
        cards = hands(env)
        new = j.take_along_axis(cols, cards // 12, axis=1) == 0
        fresh = (new & (card_rank(cards) == 8))[:, actions // 12] & (actions % 12 < 6)
        fifth = (cols > 0).sum(1) == 4
        apply = own & (
            (mode == 1)
            | ((mode == 2) & fifth)
            | ((mode == 3) & ~fifth)
            | ((mode == 4) & fifth & (b.draw_ptr >= 52))
        )
        noise = jax.random.fold_in(key, t)
        raw = jax.random.categorical(noise, logits)
        actual = jax.random.categorical(noise, j.where(apply[:, None] & fresh, -j.inf, logits))
        intervene = own & fifth & fresh[rows, raw] & (mode >= 5)
        alternate = jax.random.categorical(
            noise, j.where(new[:, actions // 12] & (actions % 12 < 6), -j.inf, logits)
        )
        discard = raw + 6
        same = j.where(mask[rows, j.minimum(discard, 95)], discard, (raw // 12) * 12 + 6)
        actual = j.where(intervene, j.where(mode == 5, alternate, same), actual)
        start = own & fresh[rows, actual]
        color = cards[rows, actual // 12] // 12
        group = j.where(fifth, 2, 1)
        book = book.at[rows, color].set(j.where(start, group, book[rows, color]))
        after, _, _, final = jax.vmap(op.match_step_with_round)(env, actual)
        end = live & final.done
        score = jax.vmap(op.expedition_scores)(final)[rows, seats]
        bad |= (
            (live & ~mask[rows, actual])
            | ((raw != actual) != ((apply & fresh[rows, raw]) | intervene))
            | (start & apply)
        )
        bins = (book[:, :, None] == j.array([1, 2])) & end[:, None, None]
        totals = j.stack(
            [j.ones_like(score), score, score == 7, score == -12, score == -3, score == -2], axis=2
        )
        counts += j.where(bins[:, :, :, None], totals[:, :, None, :], 0).sum(1)
        return t + 1, after, j.where(end[:, None], 0, book), counts, changed | (actual != raw), bad

    n = len(seats)
    blank = j.zeros(n, bool)
    _, end, _, counts, changed, bad = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, j.zeros((n, 5), j.int32), j.zeros((n, 2, 6), j.int32), blank, blank),
    )
    score = jax.vmap(op.match_score)(end)
    return score[rows, seats], score[rows, 1 - seats], counts, changed, end.done.all() & ~bad.any()


def ratio(n, y):
    # Delta-method interval on paired deals, including deals with no openings.
    v = y.sum() / n.sum()
    return v, ci((y - v * n) / n.mean())


def summary(name, folder, cfg):
    stats = []
    for i in range(cfg["reps"]):
        with np.load(folder / f"{name}-{i}.npz") as z:
            stats.append((z["scores"], z["raw"], z["changed"]))
    scores, raw, changed = map(np.stack, zip(*stats, strict=True))
    baseline = scores[:, 0]
    for k, label in enumerate(MODES[1:], 1):
        subset = {1: [0, 1], 2: [1], 3: [0], 4: [1]}[k]
        n, y, both, neither, nine, ten = np.moveaxis(raw[:, :, subset].sum(2), -1, 0)
        assert (n == both + neither + nine + ten).all()
        assert (y == 7 * both - 12 * neither - 3 * nine - 2 * ten).all()
        x = scores[:, k]
        delta = x.astype(float) - baseline
        assert ((delta == 0) | changed[:, k]).all()
        if k != 4:
            assert ((n > 0) == changed[:, k]).all()
        win = 100 * ((x > 0).astype(float) - (baseline > 0))
        points, half = ratio(n, y)
        complete, phalf = ratio(n, both)
        yield dict(
            name=name,
            mode=label,
            games=x.size,
            changed=changed[:, k].sum(),
            gain=delta.mean(),
            half=ci(delta),
            win_delta=win.mean(),
            win_half=ci(win),
            affected_gain=delta.sum() / changed[:, k].sum(),
            cohort="fifth" if k == 4 else label,
            opens=n.sum(),
            mean=points,
            mean_half=half,
            complete=complete,
            complete_half=phalf,
            threshold=(2 * n.sum() + nine.sum() + 10 * neither.sum()) / (9 * n.sum()),
        )


def run(cfg, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name in cfg["targets"]:
        file, u = cfg["models"][name]
        net, steps = load_native(Path(file))
        assert steps == 128 * u
        for rep in range(cfg["reps"]):
            path = folder / f"{name}-{rep}.npz"
            if path.exists():
                continue
            seed = cfg["seed"] + rep * 2
            initial, seats = op.paired_bank(seed, cfg["pairs"])
            key = jax.random.PRNGKey(seed + 1)
            x, c = [], []
            for m in range(len(MODES)):
                ours, opp, count, changed, ok = jax.device_get(play(net, initial, seats, key, m))
                assert ok
                if m == 0:
                    raw = count
                x.append(ours - opp)
                c.append(changed)
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, scores=np.stack(x), raw=raw, changed=np.stack(c))
            path.with_suffix(".tmp").replace(path)
            print(name, rep, flush=True)
        yield from summary(name, folder, cfg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    records = list(run(json.loads(a.config.read_text()), a.folder))
    with a.folder.with_suffix(".csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
