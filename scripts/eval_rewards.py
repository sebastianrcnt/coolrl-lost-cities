"""Evaluate each saved reward experiment checkpoint on the same paired deals."""

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.attacker import challenge
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import (
    BOTS,
    FIELDS,
    actor_weights,
    evaluate,
    paired_bank,
    paired_estimate,
)
from lost_cities_jax.ppo import load_config, restore_checkpoint


def wait_for_checkpoint(root, mode, update):
    # The next metrics row is appended only after the synchronous snapshot save.
    while True:
        for run in root.glob("*_" + mode.replace("_", "-")):
            p = run / f"update{update:04d}"
            if p.is_dir() and (
                (run / "latest").exists()
                or len((run / "metrics.jsonl").read_text().splitlines()) > update
            ):
                return p
        if (root / "train.status").exists():
            raise RuntimeError(f"Training stopped before {mode} {update}")
        time.sleep(2)


def summarize(lead, done):
    if not done:
        raise RuntimeError("Unfinished evaluation")
    return dict(
        win=paired_estimate(lead > 0), lead=paired_estimate(lead), draws=int((lead == 0).sum())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--targets", type=Path, nargs=3, required=True)
    p.add_argument("--deals", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20270118)
    p.add_argument("--sample-seed", type=int, default=20270119)
    p.add_argument("--updates", type=int, nargs="+", default=list(range(250, 3001, 250)))
    p.add_argument("--output", default="evaluation")
    args = p.parse_args()
    cfg = load_config(args.root / "terminal_win.json")
    template = create_match_train_state(cfg, jax.random.PRNGKey(0))
    out = args.root / args.output
    out.mkdir(exist_ok=True)

    def load(path, expected):
        state = restore_checkpoint(path, template)
        if int(state.step) != expected * cfg.ppo.minibatches * cfg.ppo.epochs:
            raise ValueError(f"Unexpected optimizer step for {path}")
        return actor_weights(state.params)

    targets = {
        f"ppo{i}": load(path, i) for i, path in zip((1000, 2000, 3000), args.targets, strict=True)
    }
    env, seats = paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.sample_seed)
    for mode in ("terminal_win", "terminal_margin"):
        for i in args.updates:
            dest = out / f"{mode}_{i:04d}.json"
            if dest.exists():
                continue
            path = wait_for_checkpoint(args.root, mode, i)
            net = load(path, i)
            h, lead, done = jax.device_get(evaluate(net, env, seats, BOTS.index("expert4"), key))
            data = dict(zip(FIELDS, np.moveaxis(h, -1, 0), strict=True))
            np.testing.assert_array_equal((data["points"] - data["rival"]).sum(1), lead)
            row = dict(
                mode=mode,
                update=i,
                checkpoint=str(path),
                matches=len(lead),
                seed=args.seed,
                sample_seed=args.sample_seed,
                expert4=summarize(lead, done),
                opened=float(data["opened"].mean()),
                five=float((data["opened"] == 5).mean()),
                negative=float(data["negative"].mean()),
                forced=int(data["forced"].sum()),
            )
            rivals = targets.copy()
            if mode == "terminal_margin":
                rivals["terminal_win"] = load(wait_for_checkpoint(args.root, "terminal_win", i), i)
            for name, rival in rivals.items():
                row[name] = summarize(*jax.device_get(challenge(net, rival, env, seats, key)))
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, indent=2))
            tmp.replace(dest)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
