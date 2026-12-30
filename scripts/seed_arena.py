"""Score completed runs from a seed_night block, retaining paired outcomes."""

import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

import jax
import numpy as np

from scripts.pure_arena import DEALS, load_native, op, play, summarize


def training_seed(path):
    lines = [
        line
        for line in path.read_text().splitlines()
        if line.startswith("model=") and " seed=" in line
    ]
    if len(lines) != 1 or not lines[0].startswith("model=0 "):
        raise ValueError(f"Expected one model in {path}")
    return int(dict(pair.split("=", 1) for pair in lines[0].split())["seed"])


def score(spec, job, opponent, out, bank, key):
    folder = Path(job["folder"])
    path = folder / "state.bin"
    if (
        training_seed(folder / "config.log") != spec["seed"]
        or hashlib.sha256(path.read_bytes()).hexdigest() != job["sha"]
    ):
        raise ValueError(path)
    actor, step = load_native(path)
    if step != 128 * job["updates"]:
        raise ValueError(step)
    last = None
    if "META_LAMBDA" in job["env"]:
        with (folder / "state.bin.lambda.csv").open() as stream:
            last = float(list(csv.DictReader(stream))[-1]["mean"])
    ok, totals, margin, moves, steps = jax.device_get(
        play(actor, *bank, key, opponent, record=True)
    )
    if not ok or margin.shape != (2 * DEALS,):
        raise ValueError(job)
    lengths = (moves[: int(steps)] >= 0).sum(0) / 3
    if not np.all((lengths >= 44) & (lengths <= 400)):
        raise ValueError("invalid match lengths")
    np.savez(out / f"{opponent}-{job['name']}.npz", totals=totals, margin=margin, lengths=lengths)
    return dict(
        suite=spec["suite"],
        name=job["name"],
        seed=spec["seed"],
        gpu=spec["gpu"],
        opponent=opponent,
        updates=job["updates"],
        sha=job["sha"],
        identical=job["identical"],
        last_lambda=last,
        moves_per_round=lengths.mean(),
        **summarize(totals, margin),
    )


def main(group):
    jax.config.update("jax_default_matmul_precision", "highest")
    spec = json.loads((group / "spec.json").read_text())
    jobs = [json.loads(s) for s in (group / "trained.jsonl").read_text().splitlines()]
    bank = op.paired_bank(2026122701, DEALS)
    key = jax.random.PRNGKey(2026122702)
    out = group / "arena"
    errors = 0
    with (out / "scores.jsonl").open("w") as stream:
        for opponent in ("v4", "v5") if spec["v5"] else ("v4",):
            for job in jobs:
                try:
                    row = score(spec, job, opponent, out, bank, key)
                    print(
                        json.dumps(row, default=lambda v: v.item(), allow_nan=False),
                        file=stream,
                        flush=True,
                    )
                    print(opponent, job["name"], row["win"], row["margin"])
                except Exception:
                    traceback.print_exc()
                    errors += 1
    if errors:
        raise RuntimeError(f"{errors} evaluations failed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
