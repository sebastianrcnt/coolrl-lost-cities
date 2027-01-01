"""Compare F and F with auxiliary supervision on identical closing decisions."""

import hashlib
import sys
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.deep_sets import VARIANTS, auxiliary_targets, logits
from scripts.sets_strategy import probabilities
from scripts.strategy_fixtures import bank, score
from scripts.strategy_interventions import _write
from scripts.past.suit_arena import load


@jax.jit
def advance(env, weights):
    obs = jax.vmap(op.match_observation)(env, env.round.to_move)
    _, pred = logits(weights, obs, with_aux=True)
    length, bets, points = auxiliary_targets(obs)
    action = jax.vmap(op.expert_v4_action)(env.round)
    after, _, _, _ = jax.vmap(op.match_step_with_round)(env, action)
    return after, length, bets, points, pred


def natural(weights):
    # Independent of the constructed puzzles. Each decision supplies five labels.
    env = jax.vmap(op.match_reset_from)(*op.match_bank(2026123001, 256))
    chunks = []
    for _ in range(op.MATCH_SCAN_STEPS):
        live = ~np.asarray(env.done)
        if not live.any():
            break
        env, *values = advance(env, weights)
        chunks.append([np.asarray(v)[live] for v in values])
    assert env.done.all()
    length, bets, points, pred = [np.concatenate(x) for x in zip(*chunks, strict=True)]
    rows = []
    for k in np.unique(length):
        sel = length == k
        rows.append(
            dict(
                length=int(k),
                n=int(sel.sum()),
                length_accuracy=np.mean(pred[sel, :13].argmax(-1) == length[sel]),
                wager_accuracy=np.mean(pred[sel, 13:17].argmax(-1) == bets[sel]),
                score_mae=np.abs(40 * pred[sel, 17] - points[sel]).mean(),
                score_bias=(40 * pred[sel, 17] - points[sel]).mean(),
            )
        )
    return rows


def main(folder, baseline, trained, step):
    jax.config.update("jax_default_matmul_precision", "highest")
    data = bank()
    rows = []
    stats = []
    for name, path, variant in [("F", baseline, 5), ("aux", trained, 7)]:
        net = load(path, None, step)
        assert net.weights.size == VARIANTS[variant].count
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        p = probabilities(net, data)
        ends = probabilities(net, data, True)
        rows.extend(dict(sha256=digest, **row) for row in score(data, p, name, ends))
        if name == "aux":
            obs = data["obs"]
            _, pred = logits(net.weights, obs, with_aux=True)
            length, bets, points = map(np.asarray, auxiliary_targets(obs))
            np.testing.assert_array_equal(length, data["length"])
            pred = np.asarray(pred)
            target_color = (
                np.take_along_axis(data["hand"], data["target"][:, None] // 12, axis=1) // 12
            )
            chosen = np.arange(5) == target_color
            for case in np.unique(data["template"]):
                sel = chosen & (data["template"] == case)[:, None]
                stats.append(
                    dict(
                        template=case,
                        n=int(sel.sum()),
                        length_accuracy=np.mean(pred[sel, :13].argmax(-1) == length[sel]),
                        wager_accuracy=np.mean(pred[sel, 13:17].argmax(-1) == bets[sel]),
                        score_mae=np.abs(40 * pred[sel, 17] - points[sel]).mean(),
                        score_bias=(40 * pred[sel, 17] - points[sel]).mean(),
                    )
                )
    _write(folder / f"fixtures{step}.csv", rows)
    _write(folder / f"heads{step}.csv", stats)
    _write(folder / f"natural{step}.csv", natural(net.weights))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), int(sys.argv[4]))
