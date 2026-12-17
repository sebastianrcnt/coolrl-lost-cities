"""Evaluate fixed bots with duplicate deals and both seat assignments."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import (
    BOTS,
    DEFAULT_BOTS,
    FIELDS,
    actor_weights,
    evaluate,
    paired_bank,
    paired_estimate,
    summarize,
)
from lost_cities_jax.ppo import load_config, restore_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--deals", type=int, default=4096)
    p.add_argument("--out", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--series", type=Path, help="All snapshots in a fresh run vs all bots, top choice only"
    )
    source.add_argument("--base", type=Path)
    p.add_argument("--continuation", type=Path)
    p.add_argument("--early", type=Path)
    p.add_argument("--bot", choices=BOTS, help="Only evaluate this bot (default: original three)")
    p.add_argument("--break-after", type=int)
    args = p.parse_args()
    if args.deals < 2:
        p.error("need at least two deals")
    cfg = load_config((args.series or args.base) / "config.json")
    if args.series:
        if args.early or args.continuation:
            p.error("--series accepts only one run")
        paths = {int(d.name[6:]): d for d in sorted(args.series.glob("update[0-9]*")) if d.is_dir()}
        paths[cfg.run.total_updates] = args.series / "latest"
    else:
        if not args.continuation:
            p.error("--base requires --continuation")
        paths = {1000: args.base / "latest", 2000: args.continuation / "update2000"}
    if args.early:
        paths.update({u: args.early / f"update{u}" for u in (50, 500)})
        paths.update({u: args.continuation / f"update{u}" for u in (1250, 1500, 1750)})
    args.out.mkdir(parents=True, exist_ok=False)
    bots = (args.bot,) if args.bot else (BOTS if args.series else DEFAULT_BOTS)
    template = create_match_train_state(cfg, jax.random.PRNGKey(0))
    env, seats = paired_bank(args.seed, args.deals)
    refs = {}
    results = {
        "seed": args.seed,
        "deals": args.deals,
        "paths": {u: str(v) for u, v in paths.items()},
        "scores": {},
    }
    for u, path in paths.items():
        state = restore_checkpoint(path, template)
        assert int(state.step) == u * cfg.ppo.minibatches * cfg.ppo.epochs
        net = actor_weights(state.params)
        modes = ["first", "sample"] if not args.series and u in (1000, 2000) else ["first"]
        if args.break_after is not None:
            modes = [f"deck{args.break_after}"]
        for mode in modes:
            key = jax.random.PRNGKey(20261226) if mode == "sample" else None
            for name in bots:
                i = BOTS.index(name)
                label = f"{u}_{mode}_{name}"
                h, x, done = jax.device_get(evaluate(net, env, seats, i, key, args.break_after))
                assert done
                stats = summarize(h, x)
                stats["win_margin"] = paired_estimate(x > 0)[1]
                stats["per_expedition"] = (
                    stats["points"] / (3 * stats["opened"]) if stats["opened"] else None
                )
                if i == 0:
                    assert stats["rival_opened"] == 0 and np.all(
                        h[:, :, FIELDS.index("rival")] == 0
                    )
                if u == 1000:
                    refs[mode, i] = x
                if u == 2000 and (mode, i) in refs:
                    stats["change"] = paired_estimate(x - refs[mode, i])
                np.savez_compressed(args.out / f"{label}.npz", history=h, lead=x, fields=FIELDS)
                results["scores"][label] = stats
                print(label, stats["lead"], stats.get("change"), stats["forced"], flush=True)
                (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
