"""Poll independent self-play runs and evaluate complete snapshots on paired deals."""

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


def stats(lead, done):
    if not done:
        raise RuntimeError("Incomplete matches")
    return dict(
        win=paired_estimate(lead > 0), lead=paired_estimate(lead), draws=int((lead == 0).sum())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.root / "moderate.json")
    template = create_match_train_state(cfg, jax.random.PRNGKey(0))
    arms = ("moderate", "low", "control")
    updates = [3000] if args.confirm else list(range(250, 3001, 250))
    out = args.root / ("confirm" if args.confirm else "evaluation")
    out.mkdir(exist_ok=True)
    seed, deals = (20270120, 4096) if args.confirm else (20270118, 1024)
    env, seats = paired_bank(seed, deals)
    key = jax.random.PRNGKey(seed + 1)

    def load(path, i):
        s = restore_checkpoint(path, template)
        if int(s.step) != i * cfg.ppo.minibatches * cfg.ppo.epochs:
            raise ValueError(path)
        return actor_weights(s.params)

    baseline = load(args.baseline, 3000)

    def play(net, rival):
        return stats(*jax.device_get(challenge(net, rival, env, seats, key)))

    pending = [(n, i) for i in updates for n in arms]
    while pending:
        ready = False
        for n, i in pending.copy():
            dest = out / f"{n}_{i:04d}.json"
            if dest.exists():
                pending.remove((n, i))
                continue
            run = next(args.root.glob(f"*_{n}"), None)
            if not run or not (run / "metrics.jsonl").exists():
                continue
            path = run / f"update{i:04d}"
            if not path.is_dir():
                continue
            rows = (run / "metrics.jsonl").read_text().splitlines()
            if len(rows) <= i and not (run / "latest").exists():
                continue
            net = load(path, i)
            h, x, done = jax.device_get(evaluate(net, env, seats, BOTS.index("expert4"), key))
            d = dict(zip(FIELDS, np.moveaxis(h, -1, 0), strict=True))
            np.testing.assert_array_equal(x, (d["points"] - d["rival"]).sum(1))
            recent = [json.loads(line) for line in rows[i - 20 : i]]
            hist = np.sum([r["opened_histogram"] for r in recent], axis=0)
            result = dict(
                arm=n,
                update=i,
                seed=seed,
                matches=2 * deals,
                expert=stats(x, done),
                baseline=play(net, baseline),
                self_open=float(np.average(np.arange(6), weights=hist)),
                self_five=float(hist[5] / hist.sum()),
                expert_open=float(d["opened"].mean()),
                expert_five=float((d["opened"] == 5).mean()),
                negative=float(d["negative"].mean()),
                forced=int(d["forced"].sum()),
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(dest)
            print(json.dumps(result), flush=True)
            pending.remove((n, i))
            ready = True
        if pending and not ready:
            if all((args.root / f"{job}.status").exists() for job in ("full", "mixed")):
                raise RuntimeError(f"Missing checkpoints: {pending}")
            time.sleep(3)
    if args.confirm:
        nets = {n: load(next(args.root.glob(f"*_{n}/update3000")), 3000) for n in arms}
        results = {
            f"{a}_vs_{b}": play(nets[a], nets[b])
            for a, b in (("moderate", "control"), ("low", "control"), ("moderate", "low"))
        }
        (out / "direct.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
