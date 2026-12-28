"""Evaluate a native CUDA checkpoint against native, Orbax or Expert v4/v5 opponents."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from opening_arena import load, record

from lost_cities_jax.native import load_native
from lost_cities_jax.opponents import paired_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("opponents", nargs="+", help="state.bin, Orbax checkpoint, expert4 or expert5")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deals", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026122701)
    args = parser.parse_args()
    if args.deals < 2:
        parser.error("--deals must be at least two")
    net, step = load_native(args.candidate)
    bank = paired_bank(args.seed, args.deals)
    key = jax.random.PRNGKey(args.seed + 1)
    results = {
        "candidate": str(args.candidate),
        "adam_step": step,
        "seed": args.seed,
        "deals": args.deals,
        "action_selection": "sample",
        "opponents": {},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for i, name in enumerate(args.opponents):
        path = Path(name)
        cap = 5
        if name in ("expert4", "expert5"):
            rival = None
        elif path.is_file():
            rival, _ = load_native(path)
        else:
            rival, cap = load(path)
        stats, margins = record(
            net, rival, bank, key, other_cap=cap, expert=name if rival is None else "expert4"
        )
        stats["wins"] = int((margins > 0).sum())
        stats["losses"] = int((margins < 0).sum())
        stats["margins"] = f"margins-{i}.npy"
        np.save(args.out / stats["margins"], margins)
        results["opponents"][name] = stats
        (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
        print(name, stats["win"], stats["lead"], flush=True)


if __name__ == "__main__":
    main()
