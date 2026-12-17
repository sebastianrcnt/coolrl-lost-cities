"""Continue a PPO checkpoint against fixed Expert v3, alternating learner seats."""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import jax

from lost_cities_jax.attacker import make_update
from lost_cities_jax.expert import expert_v3_action
from lost_cities_jax.match import match_reset
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.ppo import load_config, restore_checkpoint, save_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--updates", type=int, default=1000)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    cfg = load_config(args.start.parent / "config.json")
    cfg.run.seed = args.seed
    cfg.run.total_updates = args.updates
    cfg.run.experiment_name = "expert3_response"
    cfg.run.artifact_root = str(args.out.parent)
    cfg.run.checkpoint_every = 250
    rng, init_key, reset_key = jax.random.split(jax.random.PRNGKey(args.seed), 3)
    state = restore_checkpoint(args.start, create_match_train_state(cfg, init_key))
    start_step = int(state.step)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    protocol = dict(
        start=str(args.start),
        start_step=start_step,
        opponent="expert3",
        action_selection="sample",
        device=str(jax.devices()[0]),
    )
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(protocol, flush=True)
    env = jax.jit(jax.vmap(match_reset))(jax.random.split(reset_key, cfg.ppo.batch_games))
    update = make_update(cfg, opponent=expert_v3_action)
    start = time.monotonic()
    turns = 0
    with (args.out / "metrics.jsonl").open("x") as file:
        for i in range(1, args.updates + 1):
            state, env, rng, raw = update(state, None, env, rng)
            row = {k: v.item() for k, v in jax.device_get(raw).items()}
            if not all(math.isfinite(v) for v in row.values()) or row["turns"] <= 0:
                raise ValueError(row)
            turns += row["turns"]
            row.update(update=i, total=turns, seconds=time.monotonic() - start)
            print(json.dumps(row), file=file, flush=True)
            if i == 1 or i % cfg.run.log_every == 0:
                print(i, turns, round(row["lead"], 2), round(row["seconds"], 1), flush=True)
            if i in (10, 25, 50, 100, 150, args.updates) or i % cfg.run.checkpoint_every == 0:
                assert int(state.step) == start_step + i * cfg.ppo.epochs * cfg.ppo.minibatches
                save_checkpoint(args.out / f"update{i:04d}", state, cfg)
    (args.out / "latest").symlink_to(f"update{args.updates:04d}", target_is_directory=True)


if __name__ == "__main__":
    main()
