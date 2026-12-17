"""Train against each fixed target and evaluate cross-play at both turn budgets."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.attacker import challenge, make_update
from lost_cities_jax.match import match_reset
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import actor_weights, paired_bank, paired_estimate
from lost_cities_jax.ppo import load_config, restore_checkpoint, save_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    paths = json.loads(args.panel.read_text())["paths"]
    cfg = load_config(Path(paths["1000"]).parent / "config.json")
    template = create_match_train_state(cfg, jax.random.PRNGKey(0))
    targets = {
        u: actor_weights(restore_checkpoint(Path(paths[str(u)]), template).params)
        for u in (1000, 2000)
    }
    root = args.out
    root.mkdir(exist_ok=False, parents=True)
    budgets = [32768000, 131072000]
    seeds = [3101, 3102, 3103]
    if args.smoke:
        cfg.ppo.batch_games = 8
        cfg.ppo.rollout_steps = 32
        cfg.ppo.minibatches = 2
        cfg.ppo.epochs = 1
        budgets = [64, 256]
        seeds = [901]
    banks = {
        s: paired_bank(s, 16 if args.smoke else 4096)
        for s in ([901] if args.smoke else [20261224, 20261225])
    }
    update = make_update(cfg)
    reset = jax.jit(jax.vmap(match_reset))
    (root / "protocol.json").write_text(
        json.dumps(
            dict(
                action_selection="sample",
                paths=paths,
                seeds=seeds,
                budgets=budgets,
                device=str(jax.devices()[0]),
                smoke=args.smoke,
            ),
            indent=2,
        )
    )
    for seed in seeds:
        for target, net in targets.items():
            folder = root / f"vs{target}-{seed}"
            folder.mkdir()
            cfg.run.seed = seed
            cfg.run.experiment_name = folder.name
            cfg.run.artifact_root = str(root)
            (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
            rng, init_key, reset_key = jax.random.split(jax.random.PRNGKey(seed), 3)
            state = create_match_train_state(cfg, init_key)
            env = reset(jax.random.split(reset_key, cfg.ppo.batch_games))
            turns = steps = 0
            elapsed = 0.0
            for budget in budgets:
                start = time.monotonic()
                with (folder / "metrics.jsonl").open("a") as file:
                    while turns < budget:
                        state, env, rng, raw = update(state, net, env, rng)
                        metrics = {k: v.item() for k, v in jax.device_get(raw).items()}
                        if (
                            not all(np.isfinite(v) for v in metrics.values())
                            or metrics["turns"] <= 0
                        ):
                            raise ValueError(metrics)
                        steps += 1
                        turns += metrics["turns"]
                        metrics.update(
                            update=steps, total=turns, seconds=elapsed + time.monotonic() - start
                        )
                        print(json.dumps(metrics), file=file, flush=True)
                        if steps == 1 or steps % 50 == 0:
                            print(
                                folder.name,
                                steps,
                                turns,
                                round(metrics["lead"], 2),
                                round(metrics["seconds"], 1),
                                flush=True,
                            )
                elapsed += time.monotonic() - start
                save_checkpoint(folder / f"turns{budget}", state, cfg)
                for eval_seed, (initial, seats) in banks.items():
                    for opponent, fixed in targets.items():
                        margins, done = jax.device_get(
                            challenge(
                                actor_weights(state.params), fixed, initial, seats,
                                jax.random.PRNGKey(eval_seed),
                            )
                        )
                        assert done
                        np.save(folder / f"{budget}-{eval_seed}-{opponent}.npy", margins)
                        record = dict(
                            seed=seed,
                            target=target,
                            budget=budget,
                            turns=turns,
                            seconds=elapsed,
                            opponent=opponent,
                            eval_seed=eval_seed,
                            attacker_lead=paired_estimate(margins),
                            attacker_win=float((margins > 0).mean()),
                        )
                        with (root / "results.jsonl").open("a") as file:
                            print(json.dumps(record), file=file)
                        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
