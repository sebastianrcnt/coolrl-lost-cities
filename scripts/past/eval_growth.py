"""Evaluate a contiguous native PPO run on common deals for all fixed opponents."""
import argparse
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="PPO1000 run directory with update500")
    parser.add_argument("continued", type=Path, help="PPO10000 continuation directory")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    seed = 2026122701
    bank = op.paired_bank(seed, 4096)
    key = jax.random.PRNGKey(seed + 1)
    print(jax.devices(), flush=True)
    for step in range(500, 10001, 500):
        folder = args.first if step <= 1000 else args.continued
        path = folder / ("state.bin" if step in (1000, 10000) else f"state.bin.update{step}")
        net, adam = load_native(path)
        if adam != step * 128:
            raise ValueError(f"Incorrect checkpoint {path}")
        margins = {}
        for bot, name in enumerate(op.GREEDY_BOTS):
            hist, lead, done = jax.device_get(op.evaluate(net, *bank, bot, key))
            if not done or lead.shape != (8192,):
                raise RuntimeError(f"Incomplete matches at {step} vs {name}")
            op.summarize(hist, lead)
            margins[name] = lead
        np.savez(args.out / f"{step}.npz", **margins)
        print(step, (margins["expert4"] > 0).mean(), margins["expert4"].mean(), flush=True)


if __name__ == "__main__":
    main()
