"""Paired R-NaD evaluation and matched-budget PPO best-response probes."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np
from opening_arena import checkpoint, load, record

from lost_cities_jax.attacker import make_update
from lost_cities_jax.match import match_reset
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import actor_weights, paired_bank
from lost_cities_jax.ppo import load_config, save_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True, choices=[20260715, 20260716])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--direct-only", action="store_true")
    args = p.parse_args()
    seed = 2026122701
    budget = 64 if args.smoke else 32768000
    count = 8 if args.smoke else 4096
    initial = paired_bank(seed, count)
    key = jax.random.PRNGKey(seed + 1)
    run = args.out
    names = ["regular", "regular2"][:: 1 if args.seed == 20260715 else -1]
    paths = dict(
        ppo=checkpoint(names[0], 3000), rnad=run / ("update0002" if args.smoke else "update3000")
    )
    targets = {k: load(path)[0] for k, path in paths.items()}
    other = load(checkpoint(names[1], 3000))[0]
    results = dict(
        paths={k: str(path) for k, path in paths.items()},
        seed=args.seed,
        eval_seed=seed,
        budget=budget,
        attacks={},
        direct={},
    )

    def duel(a, b):
        return record(a, b, initial, key)[0]

    def write():
        tmp = run / "evaluation.tmp"
        tmp.write_text(json.dumps(results, indent=2, allow_nan=False))
        tmp.replace(run / "evaluation.json")

    for name, net in targets.items():
        results["direct"][name] = dict(expert4=duel(net, None), other_ppo=duel(net, other))
    results["direct"]["rnad"]["ppo"] = duel(targets["rnad"], targets["ppo"])
    write()
    print(results["direct"], flush=True)
    if args.direct_only:
        return

    cfg = load_config("configs/borealis.yaml")
    cfg.run.seed = 3101
    if args.smoke:
        cfg.ppo.batch_games = 8
        cfg.ppo.rollout_steps = 32
        cfg.ppo.minibatches = 2
        cfg.ppo.epochs = 1
    update = make_update(cfg)
    reset_fn = jax.jit(jax.vmap(match_reset))
    for name, target in targets.items():
        folder = run / ("vs-" + name)
        folder.mkdir(exist_ok=False)
        (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        rng, init, reset = jax.random.split(jax.random.PRNGKey(cfg.run.seed), 3)
        state = create_match_train_state(cfg, init)
        env = reset_fn(jax.random.split(reset, cfg.ppo.batch_games))
        start = time.monotonic()
        turns = 0
        with (folder / "metrics.jsonl").open("x", buffering=1) as f:
            while turns < budget:
                state, env, rng, stats = update(state, target, env, rng)
                stats = {k: v.item() for k, v in jax.device_get(stats).items()}
                if stats["turns"] <= 0 or not all(map(np.isfinite, stats.values())):
                    raise ValueError(stats)
                turns += stats["turns"]
                stats.update(total=turns, seconds=time.monotonic() - start)
                print(json.dumps(stats), file=f)
        save_checkpoint(folder / "final", state, cfg)
        attacker = actor_weights(state.params)
        results["attacks"][name] = {k: duel(attacker, net) for k, net in targets.items()}
        results["attacks"][name]["turns"] = turns
        print(name, results["attacks"][name], flush=True)
        write()


if __name__ == "__main__":
    main()
