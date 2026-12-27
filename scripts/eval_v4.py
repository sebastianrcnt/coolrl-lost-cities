"""Evaluate fresh PPO checkpoints against Expert v4 and fixed self-play opponents."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from audit_expert import FIELDS, audit

from lost_cities_jax.attacker import challenge
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import actor_weights, paired_bank, paired_estimate
from lost_cities_jax.ppo import load_config, restore_checkpoint


def summary(lead, done):
    if not done:
        raise RuntimeError("Incomplete evaluation")
    x = np.asarray(lead)
    return dict(win=paired_estimate(x > 0), draws=int((x == 0).sum()), lead=paired_estimate(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--targets", nargs=3, type=Path, required=True)
    parser.add_argument("--deals", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20270108)
    parser.add_argument("--sample-seed", type=int, default=20270109)
    parser.add_argument("--updates", type=int, nargs="+")
    args = parser.parse_args()
    cfg = load_config(args.run / "config.json")
    template = create_match_train_state(cfg, jax.random.PRNGKey(0))

    def load(path):
        return actor_weights(restore_checkpoint(path, template).params)

    targets = [load(p) for p in args.targets]
    env, seats = paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.sample_seed)
    paths = (
        [args.run / f"update{i:04d}" for i in args.updates]
        if args.updates
        else sorted(args.run.glob("update[0-9]*"))
    )
    for path in paths:
        net = load(path)
        # audit reports the expert's lead. True applies v4's final-draw rule.
        lead, counts, done = jax.device_get(audit(net, env, seats, key, True))
        row = dict(
            checkpoint=str(path),
            seed=args.seed,
            sample_seed=args.sample_seed,
            matches=len(lead),
            expert4=summary(-lead, done),
            ppo_actions=dict(zip(FIELDS, counts[1].tolist(), strict=True)),
        )
        for name, target in zip(("ppo1000", "ppo2000", "ppo3000"), targets, strict=True):
            row[name] = summary(*jax.device_get(challenge(net, target, env, seats, key)))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
