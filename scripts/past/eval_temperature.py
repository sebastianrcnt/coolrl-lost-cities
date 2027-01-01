"""Measure a fixed PPO's temperature or opening restrictions against Expert v4."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=20270110)
    p.add_argument("--sample-seed", type=int, default=20270111)
    p.add_argument("--deals", type=int, default=4096)
    p.add_argument("--openings", action="store_true", help="Test caps and Expert gates at T=1")
    args = p.parse_args()
    cfg = load_config(args.checkpoint.parent / "config.json")
    template = create_match_train_state(cfg, jax.random.PRNGKey(0))
    net = actor_weights(restore_checkpoint(args.checkpoint, template).params)
    initial, seats = paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.sample_seed)
    cases = (
        [(1.0, limit) for limit in (5, 4, 3, 0)]
        if args.openings
        else [(t, None) for t in (1.0, 0.75, 0.5, 0.25, 0.0)]
    )
    for i, (temp, limit) in enumerate(cases):
        h, lead, done = jax.device_get(
            evaluate(
                net,
                initial,
                seats,
                BOTS.index("expert4"),
                key,
                temperature=temp,
                opening_limit=limit,
            )
        )
        if not done:
            raise RuntimeError("Incomplete matches")
        d = dict(zip(FIELDS, np.moveaxis(h, -1, 0), strict=True))
        points = d["points"].sum(1)
        np.testing.assert_array_equal(points - d["rival"].sum(1), lead)
        five = (d["opened"] == 5).mean(1)
        win = (lead > 0).astype(float)
        if limit and (d["opened"] > limit).any():
            raise AssertionError("Opening cap exceeded")
        if i == 0:
            base_win, base_five = win, five
        print(
            json.dumps(
                dict(
                    checkpoint=str(args.checkpoint),
                    seed=args.seed,
                    sample_seed=args.sample_seed,
                    matches=len(lead),
                    temperature=temp,
                    opening_rule="expert" if limit == 0 else limit,
                    length=float(d["length"].mean()),
                    rival_opened=float(d["rival_opened"].mean()),
                    discards=float((d["turns"] - d["plays"]).mean()),
                    rival_points=float(d["rival"].sum(1).mean()),
                    opened=float(d["opened"].mean()),
                    five=float(five.mean()),
                    negative=float(d["negative"].mean()),
                    points=float(points.mean()),
                    lead=paired_estimate(lead),
                    win=paired_estimate(win),
                    draws=int((lead == 0).sum()),
                    win_delta=paired_estimate(win - base_win),
                    five_delta=paired_estimate(five - base_five),
                    forced=int(d["forced"].sum()),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
