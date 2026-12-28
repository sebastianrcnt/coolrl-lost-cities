"""Validate LastBill.spread on identical deals and shared action randomness.

Mode 0 leaves both proposals unchanged. Modes 1 and 2 give the last stock
review to one seat. The opponent's best reply is an offline label only.
"""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from probe_exposure import opportunities
from summarize_finish import ci

from lost_cities_jax import opponents as op
from lost_cities_jax.finish import finish
from lost_cities_jax.native import load_native


@partial(jax.jit, static_argnames=("selfplay",))
def play(net, rival, initial, seats, key, mode, *, selfplay):
    rows = j.arange(len(seats))

    def step(carry):
        t, env, counts = carry
        b = env.round
        actor = b.to_move.astype(j.int32)
        own = actor == seats
        legal = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, legal)
        if rival is not None:
            logits = j.where(own[:, None], logits, op.policy_logits(rival, obs, legal))
        raw = jax.random.categorical(jax.random.fold_in(key, t), logits)
        if rival is None and not selfplay:
            raw = j.where(own, raw, op.opponent_actions(b, legal, op.BOTS.index("expert4")))
        last = ~env.done & (env.round_idx == 2) & (b.draw_ptr == 59)
        first = last & (counts[:, 0] == 0)
        correction = jax.vmap(finish)(env, raw, legal)
        best, _ = jax.vmap(opportunities)(b, legal)
        gap = best - correction.delta
        apply = last & (mode == j.where(own, 1, 2))
        move = j.where(apply, correction.best, raw)
        after = jax.vmap(op.match_step_with_round)(env, move)[0]
        more = first & ~after.done
        reply, known = jax.vmap(opportunities)(
            after.round, jax.vmap(op.match_legal_action_mask)(after)
        )
        bad = (~env.done & ~legal[rows, move]) | (apply & ~after.done) | (last & (gap < 0))
        stats = j.stack(
            [
                first,
                first & own,
                first * gap,
                more,
                more * reply,
                more * known,
                first & correction.opening,
                first * correction.opening * gap,
                bad,
            ],
            1,
        )
        return t + 1, after, counts + stats

    _, end, counts = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, j.zeros((len(seats), 9), j.int32)),
    )
    scores = jax.vmap(op.match_score)(end)
    return end.done.all(), scores[rows, seats] - scores[rows, 1 - seats], counts


def run(cfg, folder):
    folder.mkdir(parents=True, exist_ok=True)
    nets = {}
    for name, (path, u) in cfg["models"].items():
        nets[name], step = load_native(Path(path))
        assert step == 128 * u
    for rep in range(cfg["reps"]):
        seed = cfg["seed"] + 2 * rep
        bank = op.paired_bank(seed, cfg["pairs"])
        key = jax.random.PRNGKey(seed + 1)
        for name, opp in cfg["games"]:
            dest = folder / f"{name}-{opp}-{rep:03d}.npz"
            if dest.exists():
                continue
            rival = None if opp in (name, "v4") else nets[opp]
            scores = []
            for mode in range(3):
                ok, margins, counts = jax.device_get(
                    play(nets[name], rival, *bank, key, mode, selfplay=opp == name)
                )
                assert ok and not counts[:, -1].any()
                scores.append(margins.astype(np.int32))
                if mode == 0:
                    base = counts
            bill = base[:, 2] + base[:, 4]
            assert np.array_equal(scores[1] - scores[2], bill), dest
            assert (base[:, 5] <= base[:, 4]).all()
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, counts=base, scores=scores)
            dest.with_suffix(".tmp").replace(dest)
            print(dest.stem, round(bill.mean(), 4), flush=True)


def summary(cfg, folder):
    for name, opp in cfg["games"]:
        counts, scores = [], []
        for rep in range(cfg["reps"]):
            with np.load(folder / f"{name}-{opp}-{rep:03d}.npz") as data:
                counts.append(data["counts"])
                scores.append(data["scores"])
        s = np.stack(counts)
        raw, own, rival = np.stack(scores, 1)
        bill = s[:, :, 2] + s[:, :, 4]
        assert np.array_equal(own - rival, bill)
        yield dict(
            name=name,
            opponent=opp,
            n=raw.size,
            visits=s[:, :, 0].sum(),
            bill=bill.mean(),
            half=ci(bill),
            played=s[:, :, 2].mean(),
            gifted=s[:, :, 4].mean(),
            public=s[:, :, 5].mean(),
            opening=s[:, :, 7].mean(),
            pile=s[:, :, 3].sum(),
            gift_count=(s[:, :, 4] > 0).sum(),
            nonzero=(bill > 0).sum(),
            own_gain=(own - raw).mean(),
            rival_gain=(raw - rival).mean(),
            mismatch=(own - rival != bill).sum(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    run(config, a.folder)
    records = list(summary(config, a.folder))
    with a.folder.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
