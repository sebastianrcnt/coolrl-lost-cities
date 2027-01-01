"""Score finished runs on the CPU, sampling their moves (temperature 1) and playing the best (0).

Plan: docs/plans/mmd.md. Every row is appended to --output and finished rows are skipped.
Opponents are v4, v5, v5rule (V5's rule without its search) and ``NAME=RUN:UPDATE``, which plays at the same temperature.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from eval_actors import load
from pure_arena import play

from lost_cities_jax import opponents as op
from lost_cities_jax.expert_v5 import _scores

plain = op.policy_logits


def scaled(net, obs, mask, **kwargs):
    actor, temperature = net
    if actor is None:  # V5's rule always plays its best move
        rule = jnp.where(mask, jax.vmap(_scores)(kwargs["state"].round), -jnp.inf)
        best = jax.nn.one_hot(rule.argmax(-1), mask.shape[-1], dtype=bool)
        return jnp.where(best, 0.0, -1e9)
    logits = plain(actor, obs, mask, **kwargs)
    # Large finite factor: the best move wins and illegal moves stay at the bottom.
    return logits * jnp.where(temperature == 0, 1e4, 1 / jnp.maximum(temperature, 1e-4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="NAME=RUN:UPDATE")
    parser.add_argument("--against", nargs="+", default=["v4"])
    parser.add_argument("--temperatures", type=float, nargs="+", default=[1.0, 0.0])
    parser.add_argument("--deals", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026122701)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    op.policy_logits = scaled
    env, seats = op.paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(2026122702)
    game = jax.jit(play, static_argnames="opponent")
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            r = json.loads(line)
            done.add((r["name"], r["against"], r["temperature"], r["matches"]))

    def actor(text):
        name, _, where = text.partition("=")
        run, _, update = where.rpartition(":")
        return name, load(Path(run), int(update))

    named = ("v4", "v5", "v5rule")
    rivals = [(a, None) if a in named else actor(a) for a in args.against]
    for text in args.runs:
        name, net = actor(text)
        for against, other in rivals:
            for t in args.temperatures:
                if (name, against, t, 2 * args.deals) in done:
                    continue
                bot = against in ("v4", "v5")
                valid, totals, lead = game(
                    (net, t),
                    env,
                    seats,
                    key,
                    against if bot else "direct",
                    other=None if bot else (other, t),
                )
                if not valid:
                    raise RuntimeError("Illegal move or unfinished match")
                lead = np.asarray(lead)
                row = dict(name=name, against=against, temperature=t, matches=len(lead))
                row.update(win=op.paired_estimate(lead > 0), lead=op.paired_estimate(lead))
                row["opened"] = float(np.asarray(totals)[:, 1].mean() / 3)
                print(json.dumps(row), flush=True)
                with args.output.open("a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
