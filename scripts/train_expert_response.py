"""Continue against Expert v3 or train from scratch against Expert v4 with optional self-play."""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import jax

from lost_cities_jax.attacker import make_update
from lost_cities_jax.expert import expert_v3_action, expert_v4_action
from lost_cities_jax.match import match_reset
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.ppo import load_config, restore_checkpoint, save_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--start", type=Path, help="Resume against v3")
    source.add_argument("--fresh-v4", type=Path, help="Initialize from a training config")
    parser.add_argument("--half-self-play", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--updates", type=int, default=1000)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    if args.half_self_play and not args.fresh_v4:
        parser.error("--half-self-play requires --fresh-v4")
    cfg = load_config(args.fresh_v4 or args.start.parent / "config.json")
    cfg.run.seed = args.seed
    cfg.run.total_updates = args.updates
    name = "expert4" if args.fresh_v4 else "expert3_response"
    cfg.run.experiment_name = name + ("_mixed" if args.half_self_play else "")
    cfg.run.artifact_root = str(args.out.parent)
    cfg.run.checkpoint_every = 250
    rng, init_key, reset_key = jax.random.split(jax.random.PRNGKey(args.seed), 3)
    state = create_match_train_state(cfg, init_key)
    if args.start:
        state = restore_checkpoint(args.start, state)
    start_step = int(state.step)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    protocol = dict(
        start=str(args.start) if args.start else None,
        start_step=start_step,
        opponent="expert4" if args.fresh_v4 else "expert3",
        self_play_lanes=cfg.ppo.batch_games // 2 if args.half_self_play else 0,
        expert_lanes=cfg.ppo.batch_games // (2 if args.half_self_play else 1),
        action_selection="sample",
        device=str(jax.devices()[0]),
    )
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(protocol, flush=True)
    env = jax.jit(jax.vmap(match_reset))(jax.random.split(reset_key, cfg.ppo.batch_games))
    if args.fresh_v4:
        save_checkpoint(args.out / "update0000", state, cfg)
    update = make_update(
        cfg,
        opponent=expert_v4_action if args.fresh_v4 else expert_v3_action,
        half_self_play=args.half_self_play,
    )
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
