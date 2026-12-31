"""Train Borealis or compare two checkpoints on paired deals."""

import argparse
import json
from pathlib import Path

import jax

from lost_cities_jax.match_eval import head_to_head
from lost_cities_jax.match_ppo import create_match_train_state, match_train
from lost_cities_jax.ppo import load_config, restore_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/borealis.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--resume", type=Path, help="Start new matches from these weights")
    mode.add_argument(
        "--continue",
        dest="continue_from",
        type=Path,
        help="Go on to total_updates exactly as if the run had not stopped",
    )
    mode.add_argument("--eval", type=Path, nargs=2, metavar=("A", "B"))
    parser.add_argument("--matches", type=int, default=1024, help="deal sets per seat")
    parser.add_argument("--eval-seed", type=int, default=20260717, help="Evaluation deal seed")
    parser.add_argument(
        "--snapshots",
        nargs="+",
        type=int,
        default=[],
        help="Updates to retain, including 0 for the initial model",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.smoke:
        jax.config.update("jax_platforms", "cpu")
        cfg.run.artifact_root = "runs/tmp"
        cfg.run.total_updates = 1
        cfg.ppo.batch_games = 4
        cfg.ppo.rollout_steps = 32
        cfg.ppo.minibatches = 2
        cfg.ppo.epochs = 1
    if args.eval:
        if args.matches < 1:
            parser.error("--matches must be positive")
        template = create_match_train_state(cfg, jax.random.PRNGKey(0))
        a, b = (restore_checkpoint(path, template).params for path in args.eval)
        result = head_to_head(cfg, a, b, matches=args.matches, seed=args.eval_seed)
        print(json.dumps(result, indent=2))
        return
    if any(i < 0 or i > cfg.run.total_updates for i in args.snapshots):
        parser.error("snapshot outside the training range")
    starts = dict(resume=args.resume, continue_from=args.continue_from)
    run = match_train(cfg, **starts, snapshots=tuple(args.snapshots))
    print(f"Checkpoint: {run / 'latest'}")


if __name__ == "__main__":
    main()
