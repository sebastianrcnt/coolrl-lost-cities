"""Audit packed D training states for feature leakage and independent repeat equality."""

import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np


def audit(path: Path, update: int, expected_seed: int = 0) -> str:
    raw = path.read_bytes()
    magic, n, games, turns, batch, epochs, size, seed, rng, step = struct.unpack_from("<8s9I", raw)
    if (magic, n, games, turns, batch, epochs, size, seed, step) != (
        b"LCPPO00P", 1_706_593, 512, 256, 4096, 4, 1168, expected_seed, update * 128
    ) or len(raw) != 44 + 12 * n + games * size + rng:
        raise ValueError(f"invalid header or size for {path}")
    state = np.frombuffer(raw, dtype="<f4", offset=44, count=3 * n).reshape(3, n)
    if not np.isfinite(state).all() or (state[2] < 0).any():
        raise ValueError(f"invalid weights or moments for {path}")
    actor_count = (501 + 1) * 512 + 2 * 513 * 512 + 513 * 96
    for start, width in [(0, 501), (actor_count, 681)]:
        moments = state[1:, start : start + width * 512].reshape(2, width, 512)
        kept = np.zeros(width, dtype=bool)
        kept[:421] = True
        kept[[422, 454, 464, 465, 466]] = True
        if moments[:, ~kept].any() or not moments[1, kept].any():
            raise ValueError(f"unexpected first-layer gradient support {path} width={width}")
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print("lambda,updates,sha256,repeat_sha256,equal,matches,train_seconds")
    for lam in (50, 60, 70, 80, 90, 97):
        folder = args.root / f"d{lam}"
        rows = [
            dict(field.split("=") for field in line.split())
            for line in (folder / "run.log").read_text().splitlines()
            if line.startswith("update=")
        ]
        if [int(r["update"]) for r in rows] != list(range(1, 1001)) * 2:
            raise ValueError(f"Incomplete sweep in {folder}")
        config = dict(
            x.split("=") for x in (folder / "config.log").read_text().splitlines()[0].split()
        )
        if int(config["seed"]) != args.seed or not np.isclose(float(config["gae_lambda"]), lam / 100):
            raise ValueError(f"Unexpected seed or lambda for {folder}")
        for u in (250, 500, 750, 1000):
            suffix = "" if u == 1000 else f".update{u}"
            first, second = (
                audit(args.root / f"d{lam}" / f"{run}.bin{suffix}", u, args.seed)
                for run in ("state", "repeat")
            )
            games = sum(int(r["matches"]) for r in rows[:u])
            wall = sum(float(r["seconds"]) for r in rows[:u])
            print(f"0.{lam},{u},{first},{second},{first == second},{games},{wall:.4f}")


if __name__ == "__main__":
    main()
