"""Evaluate unilateral endgame interventions with shared deals, seats and noise.
The baseline and forced one-card stopping scores are supplied by eval_finish.py.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.finish import finish
from lost_cities_jax.native import load_native


# Distinguish a stock-preserving correction from changing the draw source.
VARIANTS = ("raw", "finish", "one", "two_stock", "two_force", "all_rounds", "two_final_only")


@partial(jax.jit, static_argnames=("self_play",))
def arena(net, rival, initial, seats, key, mode, *, self_play=False):
    rows = j.arange(len(seats))

    def step(carry):
        t, env, out = carry
        b = env.round
        actor = b.to_move.astype(j.int32)
        own = (actor == seats) & ~env.done
        legal = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, legal, state=env, who=actor)
        if rival is not None:
            other = op.policy_logits(rival, obs, legal, state=env, who=actor)
            logits = j.where(own[:, None], logits, other)
        move = jax.random.categorical(jax.random.fold_in(key, t), logits)
        if rival is None and not self_play:
            move = j.where(own, move, op.opponent_actions(b, legal, op.BOTS.index("expert4")))
        f = jax.vmap(finish)(env, move, legal)
        score = jax.vmap(finish)(env, f.best, legal).delta
        gap = score - f.delta
        # At two cards keep ties, including the originally selected discard.
        two = (b.draw_ptr == 58) & (env.round_idx == 2) & own
        stock = move % 6 == 0
        first = (env.round_idx == 2) & own & (b.draw_ptr == 59)
        finish_only = f.ends & own
        one = first | finish_only
        earlier = (mode == 5) & (env.round_idx < 2) & own
        change = (
            ((mode == 1) & finish_only)
            | (((mode >= 2) & (mode <= 5)) & one)
            | ((mode == 6) & finish_only)
            | (((mode == 3) | (mode == 5) | (mode == 6)) & two & stock & (gap > 0))
            | ((mode == 4) & two)
            | (earlier & ((b.draw_ptr == 59) | ((b.draw_ptr == 58) & stock & (gap > 0))))
        )
        actual = j.where(change, f.best, move)
        after, _, _, board = jax.vmap(op.match_step_with_round)(env, actual)
        end = after.done & ~env.done
        error = (~env.done & ~legal[rows, actual]) | (one & change & ~end) | (two & (gap < 0))
        fields = j.stack(
            [
                end,
                two & stock,
                two & stock & (gap > 0),
                two * stock * gap,
                two & stock & f.opening,
                two & ~stock,
                first & ~stock,
                first * (score - f.delta),
                finish_only * f.gain,
                first & ~stock & f.opening,
                board.done & ~env.done & (board.draw_ptr < 60),
                error,
            ],
            axis=1,
        )
        return t + 1, after, out + fields

    _, end, stats = jax.lax.while_loop(
        lambda c: (c[0] < op.MATCH_SCAN_STEPS) & ~c[1].done.all(),
        step,
        (0, initial, j.zeros((len(seats), 12), j.int32)),
    )
    final = jax.vmap(op.match_score)(end)
    return end.done.all(), final[rows, seats] - final[rows, 1 - seats], stats


def run(config, output, reference):
    output.mkdir(exist_ok=True)
    nets = {}
    for name, (path, n) in config["models"].items():
        nets[name], step = load_native(Path(path))
        assert step == 128 * n
    for r in range(config["reps"]):
        seed = config["seed"] + 2 * r
        bank = op.paired_bank(seed, config["pairs"])
        key = jax.random.PRNGKey(seed + 1)
        for name, opp, forced in config["jobs"]:
            if forced:
                continue
            tag = f"{name}-vs-{opp}"
            dest = output / f"{tag}-{r:03d}.npz"
            if dest.exists():
                continue
            ref = reference / f"{tag}-raw-{r:03d}.npz"
            ref_stop = reference / f"{tag}-stop-{r:03d}.npz"
            results = {}
            for m, variant in enumerate(VARIANTS):
                # Validate the two algebraic rescoring identities on block zero.
                if r and m == 1:
                    results[variant] = results["raw"] + results["stats"][:, 8]
                    continue
                if r and m == 2:
                    results[variant] = np.load(ref_stop)["margin"]
                    continue
                ok, x, s = jax.device_get(
                    arena(
                        nets[name],
                        None if opp in ("v4", name) else nets[opp],
                        *bank,
                        key,
                        j.asarray(m, j.int32),
                        self_play=name == opp,
                    )
                )
                assert ok and (s[:, 0] == 1).all() and not s[:, -1].any()
                results[variant] = x.astype(np.int32)
                if m == 0:
                    results["stats"] = s
                    with np.load(ref) as f:
                        assert np.array_equal(x, f["margin"])
                        assert np.array_equal(s[:, 8], f["own_gain"])
                if m == 1:
                    assert np.array_equal(x, results["raw"] + results["stats"][:, 8])
                if m == 2:
                    assert np.array_equal(x, np.load(ref_stop)["margin"])
                if opp == "v4" and m == 3:
                    # V4 terminates optimally at one. No later turn can change.
                    assert np.array_equal(x, results["one"] + results["stats"][:, 3])
            with dest.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, **results)
            dest.with_suffix(".tmp").replace(dest)
            print(
                tag,
                r,
                *(round((results[v] - results["raw"]).mean(), 3) for v in VARIANTS[1:]),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(json.loads(a.reference.with_suffix(".json").read_text()), a.output, a.reference)
