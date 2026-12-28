"""Evaluate all pairs in the 500 to 10,000 native PPO series."""
import argparse
import time
from itertools import combinations
from pathlib import Path

import jax
import numpy as np
from opening_arena import paired

from lost_cities_jax import opponents as op
from lost_cities_jax.native import load_native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("continued", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    seed = 2026122701
    print(jax.devices(), flush=True)
    bank = op.paired_bank(seed, 4096)
    key = jax.random.PRNGKey(seed + 1)
    nets = {}
    for step in range(10000, 0, -500):
        folder = args.first if step <= 1000 else args.continued
        path = folder / ("state.bin" if step in (1000, 10000) else f"state.bin.update{step}")
        net, adam = load_native(path)
        if adam != step * 128:
            raise ValueError(f"Incorrect checkpoint {path}")
        nets[step] = net
    start = time.monotonic()
    for i, (a, b) in enumerate(combinations(nets, 2), 1):
        lead, stats, done = jax.device_get(paired(nets[a], nets[b], *bank, key, 5, 5))
        if not done or lead.shape != (8192,) or not (stats[:, 0] == 3).all():
            raise RuntimeError(f"Incomplete matches for {a} vs {b}")
        np.savez(args.out / f"{a}-{b}.npz", lead=lead, stats=stats)
        print(i, a, b, (lead > 0).mean(), lead.mean(), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main()
