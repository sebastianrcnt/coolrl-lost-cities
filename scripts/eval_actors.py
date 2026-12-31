"""Compare JAX training runs of different actors against experts and each other."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from pure_arena import play

from lost_cities_jax import opponents as op
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.native import load_native
from lost_cities_jax.ppo import load_config, restore_checkpoint


def load(run, update):
    """Actor of a JAX run, or of a native CUDA state regardless of the update."""
    if run.is_file():
        return load_native(run)[0]
    cfg = load_config(run / "config.json")
    state = create_match_train_state(cfg, jax.random.PRNGKey(0))
    params = restore_checkpoint(run / f"update{update:04d}", state).params
    return op.actor_weights(params, cfg.network)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Run directories or native states")
    parser.add_argument("--rivals", type=Path, nargs="*", default=[], help="One run per run")
    parser.add_argument("--native", type=Path, nargs="*", default=[], help="CUDA states to play")
    parser.add_argument("--updates", type=int, nargs="+", default=[1000])
    parser.add_argument("--bots", nargs="*", choices=op.BOTS, default=["expert4"])
    parser.add_argument("--deals", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026122701)
    parser.add_argument("--sample-seed", type=int, default=2026122702)
    args = parser.parse_args()
    if args.rivals and len(args.rivals) != len(args.runs):
        parser.error("--rivals needs one run per evaluated run")
    env, seats = op.paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.sample_seed)

    def report(run, update, opponent, lead, done, **extra):
        if not done:
            raise RuntimeError("Incomplete evaluation")
        lead = np.asarray(lead)
        row = dict(run=str(run), update=update, opponent=opponent, matches=len(lead))
        row.update(win=op.paired_estimate(lead > 0), lead=op.paired_estimate(lead), **extra)
        print(json.dumps(row), flush=True)

    for i, run in enumerate(args.runs):
        for update in args.updates:
            net = load(run, update)
            for bot in args.bots:
                history, lead, done = op.evaluate(net, env, seats, op.BOTS.index(bot), key)
                opened = float(np.asarray(history)[..., op.FIELDS.index("opened")].mean())
                report(run, update, bot, lead, done, opened=opened)
            if args.rivals:
                rival = load(args.rivals[i], update)
                done, _, lead = play(net, env, seats, key, "direct", other=rival)
                report(run, update, str(args.rivals[i]), lead, done)
            for path in args.native:
                done, _, lead = play(net, env, seats, key, "direct", other=load(path, update))
                report(run, update, str(path), lead, done)


if __name__ == "__main__":
    main()
