"""Run the no-card-head, equal-action R-NaD comparison."""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import jax

from lost_cities_jax.match import match_reset
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import actor_weights
from lost_cities_jax.ppo import load_config, save_checkpoint
from lost_cities_jax.rnad import EMA, ETA, PERIOD, References, make_iteration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--compact", action="store_true", help="Train the actor on mover rows only")
    p.add_argument(
        "--games",
        type=int,
        choices=[512, 2048, 4096],
        default=512,
        help="Keep 8192 actions per gradient step by changing the rollout horizon",
    )
    args = p.parse_args()
    cfg = load_config("configs/borealis.yaml")
    cfg.run.seed = args.seed
    cfg.run.experiment_name = "rnad"
    cfg.run.artifact_root = str(args.out.parent)
    cfg.run.total_updates = 2 if args.smoke else 3000
    cfg.run.checkpoint_every = 0
    cfg.ppo.learning_rate = 1e-4
    cfg.ppo.batch_games = args.games
    cfg.ppo.rollout_steps = 8192 // args.games
    cfg.ppo.epochs = cfg.ppo.minibatches = 1
    cfg.ppo.gae_lambda = 1.0
    cfg.ppo.entropy_coef = 0.0
    repeats = 2 if args.smoke else 16
    if args.smoke:
        cfg.ppo.batch_games = 8
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        eta=ETA,
        ema=EMA,
        period=PERIOD,
        repeats=repeats,
        device=jax.devices()[0].device_kind,
        compact=args.compact,
    )
    print(meta, flush=True)
    (args.out / "config.json").write_text(json.dumps(dict(**asdict(cfg), rnad=meta), indent=2))
    key, init, reset = jax.random.split(jax.random.PRNGKey(args.seed), 3)
    state = create_match_train_state(cfg, init)
    net = actor_weights(state.params)
    env = jax.jit(jax.vmap(match_reset))(jax.random.split(reset, cfg.ppo.batch_games))
    carry = (state, References(net, net, net), env, key)
    iteration = make_iteration(cfg, repeats, compact=args.compact)
    start = time.monotonic()
    total = 0
    with (args.out / "metrics.jsonl").open("x", buffering=1) as log:
        for i in range(1, cfg.run.total_updates + 1):
            carry, metrics = iteration(carry)
            row = {k: v.item() for k, v in jax.device_get(metrics).items()}
            if not all(map(math.isfinite, row.values())):
                raise FloatingPointError(row)
            assert row["actions"] == repeats * cfg.ppo.batch_games * cfg.ppo.rollout_steps
            total += row["actions"]
            row.update(update=i, total=total, seconds=time.monotonic() - start)
            print(json.dumps(row), file=log)
            if i == 1 or i % 50 == 0:
                print(row, flush=True)
            if i % 500 == 0 or i == cfg.run.total_updates:
                save_checkpoint(args.out / f"update{i:04d}", carry[0], cfg)


if __name__ == "__main__":
    main()
