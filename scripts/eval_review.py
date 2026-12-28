"""Matched tests of an endgame review, alternating which seat receives it.

Mode 0 = unchanged. 1 or 2 = focal or rival review. 3 = both use review.
A deterministic, per-match cross check compares 1 vs 2 with shared noise.
"""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.finish import review_endgame
from lost_cities_jax.native import load_native
from summarize_finish import ci


@partial(jax.jit, static_argnames=("selfplay",))
def play(net, rival, initial, seats, key, mode, *, selfplay):
    rows = j.arange(len(seats))

    def step(carry):
        t, env, prior, first, counts = carry
        b = env.round
        actor = b.to_move.astype(j.int32)
        own = actor == seats
        live = ~env.done
        legal = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, legal)
        if rival is not None:
            logits = j.where(own[:, None], logits, op.policy_logits(rival, obs, legal))
        raw = jax.random.categorical(jax.random.fold_in(key, t), logits)
        if rival is None and not selfplay:
            raw = j.where(own, raw, op.opponent_actions(b, legal, op.BOTS.index("expert4")))
        f = jax.vmap(review_endgame)(env, raw, prior, legal)
        review = (mode & j.where(own, 1, 2)) != 0
        actual = j.where(review, f.action, raw)
        after, _, _, board = jax.vmap(op.match_step_with_round)(env, actual)
        end = live & after.done
        last = live & (env.round_idx == 2)
        two = last & (b.draw_ptr == 58)
        one = last & (b.draw_ptr == 59)
        picked = two & ~f.stock & f.opening
        triggered = two & (f.stock | f.signal)
        event = triggered & ~first
        fields = j.stack(
            [
                end,
                live & board.done & (board.draw_ptr < 60),
                own & two & f.stock & f.opening,
                own & picked,
                own & f.signal,
                own & one & f.opening,
                own & one & (f.gap > 0),
                own & two & f.stock & (f.gap > 0),
                event * j.where(f.signal, 1, f.gap),
                event & f.signal,
                live & (raw != actual),
                live & ~legal[rows, actual],
                own & live & prior,
                triggered & ~first,
            ],
            axis=1,
        )
        return t + 1, after, f.signal & (raw == actual), first | triggered, counts + fields

    blank = j.zeros_like(seats, dtype=bool)
    _, end, _, _, out = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, blank, blank, j.zeros((len(seats), 14), j.int32)),
    )
    score = jax.vmap(op.match_score)(end)
    return end.done.all(), score[rows, seats] - score[rows, 1 - seats], out


def run(cfg, folder):
    nets = {}
    for name, (path, u) in cfg["models"].items():
        nets[name], steps = load_native(Path(path))
        assert steps == 128 * u
    folder.mkdir(exist_ok=True, parents=True)
    for rep in range(cfg["reps"]):
        seed = cfg["seed"] + 2 * rep
        bank = op.paired_bank(seed, cfg["pairs"])
        key = jax.random.PRNGKey(seed + 1)
        for name, opp in cfg["games"]:
            tag = f"{name}-{opp}-{rep:03d}"
            dest = folder / f"{tag}.npz"
            if dest.exists():
                continue
            ys = []
            rival = None if opp in (name, "v4") else nets[opp]
            for mode in range(4):
                ok, x, s = jax.device_get(
                    play(nets[name], rival, *bank, key, mode, selfplay=opp == name)
                )
                assert ok and (s[:, 0] == 1).all() and not s[:, 11].any()
                if mode == 0:
                    stats = s
                    assert not stats[:, 10].any()
                ys.append(x.astype(np.int32))
            out = np.stack(ys)
            spread = out[1] - out[2]
            assert (spread >= stats[:, 8]).all(), (tag, spread.min())
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, stats=stats, scores=out)
            dest.with_suffix(".tmp").replace(dest)
            print(tag, *(round((x - ys[0]).mean(), 4) for x in ys[1:]), flush=True)


def summary(cfg, folder):
    for name, opp in cfg["games"]:
        data = []
        for r in range(cfg["reps"]):
            with np.load(folder / f"{name}-{opp}-{r:03d}.npz") as f:
                data.append(dict(f))
        raw, own, rival, both = np.stack([d["scores"] for d in data], 1).astype(float)
        s = np.stack([d["stats"] for d in data]).astype(float)
        spread = own - rival
        delta = own - raw
        win = 100 * ((own > 0).astype(float) - (raw > 0))
        assert (spread >= s[:, :, 8]).all()
        rec = dict(
            name=name,
            opponent=opp,
            n=raw.size,
            raw=raw.mean(),
            review=own.mean(),
            rival=rival.mean(),
            both=both.mean(),
            both_win=100 * (both > 0).mean(),
            spread=spread.mean(),
            spread_ci=ci(spread),
            floor=s[:, :, 8].mean(),
            delta=delta.mean(),
            delta_ci=ci(delta),
            win=100 * (raw > 0).mean(),
            win_gain=win.mean(),
            win_ci=ci(win),
            better=(delta > 0).sum(),
            worse=(delta < 0).sum(),
            min_spread=spread.min(),
            max_spread=spread.max(),
        )
        for k, field in enumerate(
            [
                "ends",
                "cap",
                "open_stock",
                "open_pile",
                "bad_pile",
                "open_one",
                "wrong_one",
                "wrong_stock",
                "floor_total",
                "first_bad_pile",
                "changed",
                "illegal",
                "responses",
                "first",
            ]
        ):
            rec[field] = s[:, :, k].sum()
        yield rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    if not a.summary:
        run(cfg, a.folder)
    rows = list(summary(cfg, a.folder))
    with a.folder.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
