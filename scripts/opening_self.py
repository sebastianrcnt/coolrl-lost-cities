"""Frozen self-play snapshots with a common deal bank and both players counted."""

import argparse
import json

import jax
import numpy as np
from calibrate_openings import measure
from opening_arena import ROOT, checkpoint, load

from lost_cities_jax import opponents as op


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+")
    p.add_argument("--steps", type=int, nargs="+", default=[2500, 2750, 3000])
    p.add_argument("--seed", type=int, default=20270211)
    p.add_argument("--deals", type=int, default=1024)
    args = p.parse_args()
    env, _ = op.paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.seed + 1)
    out = ROOT / "self"
    out.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        for i in args.steps:
            dest = out / f"{arm}_{i:04d}_{args.seed}.json"
            if dest.exists():
                continue
            net, cap = load(checkpoint(arm, i))
            row = dict(arm=arm, step=i, seed=args.seed, deals=args.deals)
            for limit in sorted({cap, 5}):
                hist, done = jax.device_get(measure(net, env, key, limit))
                if not done or hist.sum() != 12 * args.deals or hist[limit + 1 :].any():
                    raise RuntimeError("Incomplete self-play or cap violation")
                row[str(limit)] = dict(
                    hist=hist.tolist(),
                    mean=float(np.average(np.arange(6), weights=hist)),
                    three_four=float(hist[3:5].sum() / hist.sum()),
                )
            dest.write_text(json.dumps(row, indent=2))
            print(arm, i, row["5"], flush=True)


if __name__ == "__main__":
    main()
