"""Change only the odds of a fourth or fifth opening in a frozen policy."""

import argparse
import json

import jax
import numpy as np
from opening_arena import ROOT, checkpoint, load, record

from lost_cities_jax import opponents as op


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm")
    p.add_argument("opponents", nargs="+")
    p.add_argument("--seed", type=int, default=20270301)
    p.add_argument("--deals", type=int, default=2048)
    p.add_argument("--step", type=int, default=3000)
    p.add_argument("--levels", type=float, nargs="+", default=[0, -2, -4, -8, -32, 2, 4])
    args = p.parse_args()
    net, cap = load(checkpoint(args.arm, args.step))
    if cap != 5:
        raise ValueError("For an unrestricted policy only")
    bank = op.paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.seed + 1)
    out = ROOT / "bias"
    out.mkdir(parents=True, exist_ok=True)
    for opp in args.opponents:
        if opp == args.arm:
            other, other_cap = net, cap
        else:
            other, other_cap = load(checkpoint(opp, 3000)) if opp != "expert4" else (None, 5)
        suffix = "" if args.step == 3000 else f"_step{args.step}"
        path = out / f"{args.arm}_{opp}_{args.seed}_{args.deals}{suffix}.json"
        results = {}
        leads = {}
        for start in [5, 4]:
            for v in dict.fromkeys([0.0, *args.levels]):
                if v == 0 and start == 4:
                    continue
                bias = np.where(np.arange(1, 6) >= start, v, 0).astype(np.float32)
                row, x = record(net, other, bank, key, 5, other_cap, bias)
                label = f"{start}_{v:g}" if v else "natural"
                if not v:
                    reference = x
                row["win_change"] = op.paired_estimate((x > 0).astype(int) - (reference > 0))
                row["lead_change"] = op.paired_estimate(x - reference)
                row["bias"] = bias.tolist()
                leads[label] = x
                results[label] = row
                print(
                    args.arm,
                    opp,
                    label,
                    round(row["opened"], 3),
                    round(row["three_four"], 3),
                    round(row["win"][0], 4),
                    np.round(row["win_change"], 4),
                    flush=True,
                )
        path.write_text(json.dumps(results, indent=2))
        np.savez_compressed(path.with_suffix(".npz"), **leads)


if __name__ == "__main__":
    main()
