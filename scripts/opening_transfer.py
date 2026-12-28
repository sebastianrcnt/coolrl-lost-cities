"""Swap only the probability of opening the fifth expedition on each turn."""

import argparse
import json

import jax
import numpy as np
from opening_arena import ROOT, checkpoint, load, record

from lost_cities_jax import opponents as op


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--seed", type=int, default=20270315)
    p.add_argument("--deals", type=int, default=4096)
    args = p.parse_args()
    env = op.paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.seed + 1)
    out = ROOT / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    nets = {}
    for name in (args.a, args.b):
        nets[name], limit = load(checkpoint(name, 3000))
        if limit != 5:
            raise ValueError("Requires unrestricted policies")
    for actor, donor in ((args.a, args.b), (args.b, args.a)):
        for opponent, rival in dict(expert4=None, **nets).items():
            natural, x = record(nets[actor], rival, env, key)
            swapped, y = record(nets[actor], rival, env, key, donor=nets[donor])
            row = dict(
                actor=actor,
                donor=donor,
                opponent=opponent,
                seed=args.seed,
                deals=args.deals,
                natural=natural,
                swapped=swapped,
                win_change=op.paired_estimate((y > 0).astype(int) - (x > 0)),
                lead_change=op.paired_estimate(y - x),
            )
            dest = out / f"{actor}_{donor}_{opponent}_{args.seed}.json"
            dest.write_text(json.dumps(row, indent=2))
            np.savez_compressed(dest.with_suffix(".npz"), natural=x, swapped=y)
            print(
                actor,
                donor,
                opponent,
                np.round(
                    [
                        natural["five"],
                        swapped["five"],
                        natural["win"][0],
                        swapped["win"][0],
                        *row["win_change"],
                    ],
                    4,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
