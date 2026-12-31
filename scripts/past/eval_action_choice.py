"""Evaluate sampled ONNX policies against themselves and discard-only play."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import onnx

from lost_cities_jax.match import (
    match_legal_action_mask,
    match_reset_from,
    match_score,
    match_step_with_round,
)
from lost_cities_jax.match_eval import MATCH_SCAN_STEPS, match_bank
from lost_cities_jax.match_obs import match_observation
from lost_cities_jax.ppo import mask_logits
from lost_cities_jax.types import DISCARD, DRAW_DECK, N_DRAW_SOURCES

N = 512


@jax.jit
def play(net, seat, discard, initial):
    key = jax.random.fold_in(jax.random.PRNGKey(20261223), seat)

    def step(pair):
        t, s, zeros = pair
        who = s.round.to_move.astype(jnp.int32)
        x = jax.vmap(match_observation)(s, who)
        for k, b in net[:-1]:
            x = jax.nn.relu(x @ k + b)
        logits = mask_logits(x @ net[-1][0] + net[-1][1], jax.vmap(match_legal_action_mask)(s))
        sampled = jax.random.categorical(jax.random.fold_in(key, t), logits)
        action = jnp.where(
            discard & (who != seat), DISCARD * N_DRAW_SOURCES + DRAW_DECK, sampled
        )
        after, _, _, board = jax.vmap(match_step_with_round)(s, action)
        zero = board.done & ~s.done & (board.col_len[:, seat, :].sum(-1) == 0)
        return t + 1, after, zeros + zero

    t, s, zeros = jax.lax.while_loop(
        lambda a: (a[0] < MATCH_SCAN_STEPS) & ~a[1].done.all(),
        step,
        (0, initial, jnp.zeros(N, jnp.int32)),
    )
    pts = jax.vmap(match_score)(s)
    return (pts[:, 0] - pts[:, 1]) * (1 - 2 * seat), zeros, s.done.all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    initial = jax.vmap(match_reset_from)(*match_bank(20261222, N))
    for path in args.models:
        w = {
            a.name: jnp.asarray(onnx.numpy_helper.to_array(a))
            for a in onnx.load(path).graph.initializer
        }
        net = tuple(
            (w[n + ".weight"], w[n + ".bias"]) for n in ["dense_0", "dense_1", "dense_2", "actor"]
        )
        for discard in (True, False):
            scores = []
            counts = []
            for seat in (0, 1):
                x, z, done = play(net, seat, discard, initial)
                assert bool(done)
                scores.append(np.array(x))
                counts.append(np.array(z))
            x = np.stack(scores)
            print(
                json.dumps(
                    dict(
                        path=str(path),
                        action_selection="sample",
                        discard=discard,
                        win=float((x > 0).mean()),
                        draw=int((x == 0).sum()),
                        lead=float(x.mean()),
                        halfwidth=float(1.96 * x.mean(0).std(ddof=1) / np.sqrt(N)),
                        no_open=int(np.sum(counts)),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
