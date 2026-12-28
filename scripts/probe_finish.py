"""Compare policies on identical public views before any action at stock sizes 1 and 2.

The reference policy generates boards. Each probe then sees the same observation
and legal mask. The loss is conditional on drawing stock, evaluated exactly over
the placement distribution. At stock size 2 it is an immediate gap, not a claim
about expected final score against an arbitrary opponent.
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
from lost_cities_jax.action_review import play_deltas
from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.native import load_native
from summarize_finish import ci


@partial(jax.jit, static_argnames=("expert",))
def snapshot(net, initial, seats, key, remaining, *, expert):
    def turn(carry):
        t, env = carry
        actor = env.round.to_move.astype(j.int32)
        legal = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, legal)
        move = jax.random.categorical(jax.random.fold_in(key, t), logits)
        if expert:
            move = j.where(
                actor == seats,
                move,
                op.opponent_actions(env.round, legal, op.BOTS.index("expert4")),
            )
        after, _, _, _ = jax.vmap(op.match_step_with_round)(env, move)
        frozen = (env.round_idx == 2) & (env.round.draw_ptr == 60 - remaining)
        return t + 1, jax.tree.map(
            lambda a, b: j.where(frozen.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), env, after
        )

    def running(c):
        t, env = c
        ready = (env.round_idx == 2) & (env.round.draw_ptr == 60 - remaining)
        return (t < op.MATCH_SCAN_STEPS) & ~(env.done | ready).all()

    _, env = jax.lax.while_loop(running, turn, (0, initial))
    b = env.round
    actor = b.to_move.astype(j.int32)
    legal = jax.vmap(op.match_legal_action_mask)(env)
    obs = jax.vmap(op.match_observation)(env, actor)
    play, opening = jax.vmap(play_deltas)(b, jax.vmap(current_hand_sorted)(b))
    gains = j.stack([play, j.zeros_like(play)], axis=-1).reshape(len(seats), 16)
    ok = ~env.done & (env.round_idx == 2) & (b.draw_ptr == 60 - remaining)
    counts = (b.col_len[j.arange(len(seats)), actor] > 0).sum(1)
    return ok, obs, legal, gains, actor == seats, counts, opening


@jax.jit
def probe(net, obs, legal, gains, opening):
    logits = op.policy_logits(net, obs, legal)
    stock = logits[:, ::6]
    probs = jax.nn.softmax(stock, axis=1)
    best = j.where(legal[:, ::6], gains, -100).max(1, keepdims=True)
    cost = best - gains
    gap = (probs * cost).sum(1)
    greedy = j.take_along_axis(cost, j.argmax(stock, axis=1)[:, None], axis=1)[:, 0]
    mass = jax.nn.softmax(logits, axis=1)[:, ::6].sum(1)
    opened = (probs[:, ::2] * opening).sum(1)
    open_gap = (probs[:, ::2] * opening * cost[:, ::2]).sum(1)
    discarded = (probs[:, 1::2] * cost[:, 1::2]).sum(1)
    return j.stack(
        [
            gap,
            greedy,
            (probs * (cost > 0)).sum(1),
            greedy > 0,
            mass,
            gap * mass,
            opened,
            open_gap,
            discarded,
        ]
    )


def run(config, output):
    models = {}
    for name, (file, n) in config["models"].items():
        models[name], steps = load_native(Path(file))
        assert steps == 128 * n
    output.mkdir(exist_ok=True, parents=True)
    for name, rival in config["sources"]:
        assert rival in ("v4", name)
        for rem in [1, 2]:
            tag = f"{name}-{rival}-{rem}"
            for rep in range(config["reps"]):
                path = output / f"{tag}-{rep:03d}.npz"
                if path.exists():
                    continue
                seed = config["seed"] + 2 * rep
                bank = op.paired_bank(seed, config["pairs"])
                key = jax.random.PRNGKey(seed + 1)
                ok, obs, legal, gains, own, counts, opening = snapshot(
                    models[name], *bank, key, rem, expert=rival == "v4"
                )
                result = {
                    "ok": ok,
                    "own": own,
                    "counts": counts,
                    "new": opening.any(1),
                    "best": j.where(legal[:, ::6], gains, -100).max(1),
                }
                for m, net in models.items():
                    result[m] = probe(net, obs, legal, gains, opening)
                result = jax.device_get(result)
                with path.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(stream, **result)
                path.with_suffix(".tmp").replace(path)
                print(tag, rep, ok.sum().item(), flush=True)


def summary(config, output):
    for name, rival in config["sources"]:
        for rem in [1, 2]:
            tag = f"{name}-{rival}-{rem}"
            data = []
            for rep in range(config["reps"]):
                with np.load(output / f"{tag}-{rep:03d}.npz") as f:
                    data.append(dict(f))
            ok = np.stack([d["ok"] for d in data])
            assert ok.all(), "some matches never saw this decision"
            same = np.stack([d["own"] for d in data])
            counts = np.stack([d["counts"] for d in data])
            new = np.stack([d["new"] for d in data])
            best = np.stack([d["best"] for d in data])
            groups = [
                ("all", ok),
                ("own", same),
                ("other", ~same),
                ("choice", new),
                ("no_choice", ~new),
            ]
            groups += [(f"k{k}", counts == k) for k in range(6)]
            for m in config["models"]:
                a = np.stack([d[m] for d in data], axis=1)
                assert np.isfinite(a).all() and (a >= -1e-5).all()
                base = np.stack([d[config["baseline"]][0] for d in data])
                delta = a[0] - base
                for subset, mask in groups:
                    if not mask.any():
                        continue
                    g, greedy, err, err_g, mass, total, opened, open_gap, disc_gap = a[
                        :, mask
                    ].mean(1, dtype=np.float64)
                    yield dict(
                        source=name,
                        opponent=rival,
                        remaining=rem,
                        model=m,
                        subset=subset,
                        n=mask.sum(),
                        gap=g,
                        greedy_gap=greedy,
                        error=100 * err,
                        greedy_error=100 * err_g,
                        stock=100 * mass,
                        loss=total,
                        open_prob=100 * opened,
                        open_gap=open_gap,
                        discard_gap=disc_gap,
                        avg_best=best[mask].mean(),
                        has_new=100 * new[mask].mean(),
                        vs_base=delta[mask].mean(),
                        ci=ci(delta) if subset == "all" else "",
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    if not args.summary:
        run(cfg, args.output)
    rows = list(summary(cfg, args.output))
    with args.output.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
