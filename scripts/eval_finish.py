"""Paired terminal-decision audit. Inputs are native checkpoints and Expert V4.

A terminal-only correction is evaluated by exact rescoring of the same game.
The optional 'stop' intervention can change play, so it needs its own rollout.
"""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.finish import finish
from lost_cities_jax.native import load_native


FIELDS = (
    "terminal",
    "own_end",
    "own_gain",
    "other_gain",
    "opening",
    "discard",
    "wager",
    "number",
    "lost_open",
    "lost_discard",
    "lost_wager",
    "lost_number",
    "one_left",
    "declined_stop",
    "risky_open",
    "risk",
    "opens",
    "forced",
    "term_loss_10",
    "term_loss_20",
    "term_loss_40",
    "invalid",
)


@partial(jax.jit, static_argnames=("self_play",))
def evaluate(net, rival, initial, seats, key, force_stop, *, self_play=False):
    rows = j.arange(len(seats))

    def turn(carry):
        t, env, stats = carry
        b = env.round
        actor = b.to_move.astype(j.int32)
        own = actor == seats
        live = ~env.done
        legal = jax.vmap(op.match_legal_action_mask)(env)
        obs = jax.vmap(op.match_observation)(env, actor)
        logits = op.policy_logits(net, obs, legal, state=env, who=actor)
        if rival is not None:
            other = op.policy_logits(rival, obs, legal, state=env, who=actor)
            logits = j.where(own[:, None], logits, other)
        proposal = jax.random.categorical(jax.random.fold_in(key, t), logits)
        if rival is None and not self_play:
            expert = op.opponent_actions(b, legal, op.BOTS.index("expert4"))
            proposal = j.where(own, proposal, expert)

        f = jax.vmap(finish)(env, proposal, legal)
        one = (env.round_idx == 2) & (b.draw_ptr == 59) & own & live
        override = force_stop & own & (one | f.ends)
        move = j.where(override, f.best, proposal)
        after, _, _, final = jax.vmap(op.match_step_with_round)(env, move)
        terminal = after.done & live
        mine = own & terminal
        gain = j.where(mine & ~override, f.gain, 0)
        wrong = gain > 0
        discard = proposal % 12 >= 6
        wager = (~discard) & (~f.opening) & (f.delta < 0)
        number = (~discard) & (~f.opening) & (~wager)
        continued = one & ~terminal
        best = jax.vmap(finish)(env, f.best, legal)
        before_pts = jax.vmap(op.expedition_scores)(b)[rows, actor].sum(1)
        after_pts = jax.vmap(op.expedition_scores)(final)[rows, actor].sum(1)
        checks = (
            legal[rows, move]
            & legal[rows, f.best]
            & ((f.ends | override) == terminal)
            & (after_pts - before_pts == j.where(override, best.delta, f.delta))
            & (best.delta >= f.delta)
            & (~f.ends | (f.gain == best.delta - f.delta))
        )
        fields = j.stack(
            [
                terminal,
                mine,
                gain,
                j.where(~own & terminal, f.gain, 0),
                wrong & f.opening,
                wrong & discard,
                wrong & wager,
                wrong & number,
                gain * f.opening,
                gain * discard,
                gain * wager,
                gain * number,
                one,
                continued,
                continued & f.opening,
                continued * (best.delta - f.delta),
                live * final.done * (final.col_len[rows, seats] > 0).sum(1),
                live & final.done & (final.draw_ptr < 60),
                gain >= 10,
                gain >= 20,
                gain >= 40,
                live & ~checks,
            ],
            axis=1,
        )
        return t + 1, after, stats + fields

    _, end, records = jax.lax.while_loop(
        lambda carry: (carry[0] < op.MATCH_SCAN_STEPS) & ~carry[1].done.all(),
        turn,
        (0, initial, j.zeros((len(seats), len(FIELDS)), j.int32)),
    )
    totals = jax.vmap(op.match_score)(end)
    return end.done.all(), totals[rows, seats] - totals[rows, 1 - seats], records


def audit(net, rival, bank, key, force_stop=False, self_play=False):
    ok, margin, stats = jax.device_get(
        evaluate(net, rival, *bank, key, force_stop, self_play=self_play)
    )
    out = dict(zip(FIELDS, stats.T, strict=True))
    assert ok and (out["terminal"] == 1).all() and not out["invalid"].any()
    assert np.array_equal(
        sum(out["lost_" + k] for k in ("open", "discard", "wager", "number")), out["own_gain"]
    )
    assert not np.any(out["own_gain"] * out["other_gain"])
    return {"margin": margin.astype(np.int32), **out}


def run(config, output):
    models = {}
    for name, (file, n) in config["models"].items():
        models[name], steps = load_native(Path(file))
        assert steps == 128 * n
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for rep in range(config["reps"]):
        seed = config["seed"] + 2 * rep
        bank = op.paired_bank(seed, config["pairs"])
        key = jax.random.PRNGKey(seed + 1)
        for name, rival, force_stop in config["jobs"]:
            tag = f"{name}-vs-{rival}-{'stop' if force_stop else 'raw'}-{rep:03d}"
            dest = output / (tag + ".npz")
            if dest.exists():
                continue
            assert rival == "v4" or rival in models
            result = audit(
                models[name],
                None if rival in ("v4", name) else models[rival],
                bank,
                key,
                force_stop,
                rival == name,
            )
            with dest.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, **result)
            dest.with_suffix(".tmp").replace(dest)
            x, g = result["margin"], result["own_gain"]
            print(
                tag,
                round(x.mean(), 3),
                round((x > 0).mean() * 100, 3),
                round(g.mean(), 4),
                int((g > 0).sum()),
                flush=True,
            )


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.output)
