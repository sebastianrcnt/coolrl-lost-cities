"""Unilateral late-opening cap. Identical policy, deal, seat and Gumbel noise.

Only the focal player's *new* expedition actions are masked once the deck
reaches a threshold. Existing columns, discards, and all legal draw sources
remain available. No change to scores, game rules or opponent.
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
from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.finish import review_endgame
from lost_cities_jax.native import load_native
from summarize_finish import ci


@partial(jax.jit, static_argnames=("selfplay",))
def evaluate(net, rival, initial, seats, key, cap, window, mode=0, *, selfplay):
    rows = j.arange(len(seats))

    def step(carry):
        t, env, out, prior = carry
        b = env.round
        actor = b.to_move.astype(j.int32)
        own = (actor == seats) & ~env.done
        mask = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, mask)
        if rival is not None:
            logits = j.where(own[:, None], logits, op.policy_logits(rival, obs, mask))
        cols = b.col_len[rows, actor]
        opened = (cols > 0).sum(1)
        active = own & (opened >= cap) & (60 - b.draw_ptr <= window)
        colors = jax.vmap(current_hand_sorted)(b) // 12
        fresh = j.take_along_axis(cols, colors, axis=1) == 0
        acts = j.arange(96)
        blocked = active[:, None] & fresh[:, acts // 12] & (acts % 12 < 6)
        # The combined policy lets the two-card review handle D <= 2.
        blocked &= ((mode == 0) | (b.draw_ptr < 58))[:, None]
        subkey = jax.random.fold_in(key, t)
        proposal = jax.random.categorical(subkey, logits)
        actual = jax.random.categorical(subkey, j.where(blocked, -j.inf, logits))
        if rival is None and not selfplay:
            actual = j.where(own, actual, op.opponent_actions(b, mask, op.BOTS.index("expert4")))
        masked = actual
        # These interventions are unilateral. Mode 1 only changes stock
        # plays at D=2 and stops at D=1. Mode 2 also avoids costly openings.
        # Mode 3 adds the response to a public mistake. Mode 4 repeats the
        # whole review in all three rounds, an empirical extension.
        check = env._replace(round_idx=j.where(mode == 4, 2, env.round_idx))
        f = jax.vmap(review_endgame)(check, masked, prior, mask)
        active = (mode >= 1) & (
            f.stock
            | (b.draw_ptr == 59)
            | (b.step_count == 399)
            | ((mode >= 2) & f.signal)
            | ((mode >= 3) & prior)
        )
        actual = j.where(own & active, f.action, masked)
        signal = f.signal & (actual == masked)
        changed = own & (proposal != actual)
        after, _, _, final = jax.vmap(op.match_step_with_round)(env, actual)
        end = final.done & ~env.done
        lengths = final.col_len[rows, seats]
        pts = jax.vmap(op.expedition_scores)(final)[rows, seats]
        actual_bad = ~mask[rows, actual] | blocked[rows, actual]
        error = (~env.done & actual_bad) | ((own & (proposal != masked)) != blocked[rows, proposal])
        fields = j.stack(
            [
                changed,
                end,
                end * (lengths > 0).sum(1),
                end * ((lengths > 0) & (pts < 0)).sum(1),
                end * pts.sum(1),
                end * (final.draw_ptr < 60),
                error,
            ],
            axis=1,
        )
        return t + 1, after, out + fields, signal

    _, end, stats, _ = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, j.zeros((len(seats), 7), j.int32), j.zeros_like(seats, dtype=bool)),
    )
    scores = jax.vmap(op.match_score)(end)
    return end.done.all(), scores[rows, seats] - scores[rows, 1 - seats], stats, scores[rows, seats]


def cases(config):
    for case in config["cases"]:
        k, w, *mode = case
        yield k, w, mode[0] if mode else 0, "-".join(map(str, case))


def run(config, folder):
    nets = {}
    folder.mkdir(exist_ok=True, parents=True)
    for name, (path, u) in config["models"].items():
        nets[name], step = load_native(Path(path))
        assert step == 128 * u
    for rep in range(config["reps"]):
        seed = config["seed"] + 2 * rep
        bank = op.paired_bank(seed, config["pairs"])
        key = jax.random.PRNGKey(seed + 1)
        for name, rival in config["games"]:
            opponent = None if rival in ("v4", name) else nets[rival]
            for cap, window, mode, label in cases(config):
                tag = f"{name}-{rival}-{label}-{rep:03d}"
                dest = folder / f"{tag}.npz"
                if dest.exists():
                    continue
                ok, x, stats, own = jax.device_get(
                    evaluate(
                        nets[name], opponent, *bank, key, cap, window, mode, selfplay=rival == name
                    )
                )
                assert ok and (stats[:, 1] == 3).all() and not stats[:, -1].any()
                assert np.array_equal(own, stats[:, 4])
                if window == 44:
                    assert (stats[:, 2] <= 3 * cap).all()
                with dest.with_suffix(".tmp").open("wb") as f:
                    np.savez_compressed(f, margin=x, stats=stats)
                dest.with_suffix(".tmp").replace(dest)
                print(tag, round(x.mean(), 3), round((x > 0).mean() * 100, 3), flush=True)


def summary(config, folder):
    for name, opp in config["games"]:

        def read(label):
            x, s = [], []
            for rep in range(config["reps"]):
                with np.load(folder / f"{name}-{opp}-{label}-{rep:03d}.npz") as z:
                    x.append(z["margin"])
                    s.append(z["stats"])
            return np.stack(x).astype(float), np.stack(s).astype(float)

        raw, base = read("5-0")
        for k, w, mode, label in cases(config):
            x, s = read(label)
            d = x - raw
            win = 100 * ((x > 0).astype(float) - (raw > 0))
            changed = s[:, :, 0] > 0
            assert not np.any((d != 0) & ~changed)
            yield dict(
                model=name,
                rival=opp,
                mode=mode,
                cap=k,
                window=w,
                n=x.size,
                changed=100 * changed.mean(),
                margin=x.mean(),
                win=100 * (x > 0).mean(),
                delta=d.mean(),
                half=ci(d),
                win_delta=win.mean(),
                win_half=ci(win),
                opens=s[:, :, 2].mean() / 3,
                red=s[:, :, 3].mean() / 3,
                points=s[:, :, 4].mean() / 3,
                own_delta=(s[:, :, 4] - base[:, :, 4]).mean(),
                opp_delta=(s[:, :, 4] - base[:, :, 4] - d).mean(),
                forced=s[:, :, 5].sum(),
                better=(d > 0).sum(),
                worse=(d < 0).sum(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    if not a.summary:
        run(c, a.folder)
    records = list(summary(c, a.folder))
    with a.folder.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
