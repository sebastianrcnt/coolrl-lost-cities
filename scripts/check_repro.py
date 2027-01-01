"""Compare two independently completed JAX training runs on the host CPU."""

import argparse
import json
from itertools import chain
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.ppo import load_config, restore_checkpoint


def compare_arrays(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Non-finite values in {name}")
    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
        raise ValueError(f"Different arrays at {name}")


def metrics(run):
    with (run / "metrics.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            row.pop("iteration_seconds")
            row.pop("elapsed_seconds")
            yield json.dumps(row, sort_keys=True, allow_nan=False)


def compare(a, b, prefix=None):
    if a.samefile(b) or (a / "latest").samefile(b / "latest"):
        raise ValueError("Two independent runs are required")
    cfg = load_config(a / "config.json")
    other = load_config(b / "config.json")
    other.run.artifact_root = cfg.run.artifact_root
    if cfg != other:
        raise ValueError("Training configurations differ")
    second = metrics(b)
    if prefix is not None:
        before = load_config(prefix / "config.json")
        before.run.artifact_root = cfg.run.artifact_root
        before.run.total_updates = cfg.run.total_updates
        if before != cfg:
            raise ValueError("Prefix configuration differs")
        second = chain(metrics(prefix), second)
    last = -1
    for x, y in zip(metrics(a), second, strict=True):
        update = json.loads(x)["update"]
        if x != y or update != last + 1:
            raise ValueError(f"Different or missing metrics at update {update}")
        last = update
    if last < 0 or last + 1 != cfg.run.total_updates:
        raise ValueError("Incomplete training history")
    template = create_match_train_state(cfg, jax.random.PRNGKey(0))
    states = [restore_checkpoint(run / "latest", template) for run in (a, b)]
    for (path, x), y in zip(
        jax.tree.leaves_with_path(states[0]), jax.tree.leaves(states[1]), strict=True
    ):
        compare_arrays(jax.tree_util.keystr(path), x, y)
    with np.load(a / "latest.progress.npz") as left, np.load(b / "latest.progress.npz") as right:
        if set(left.files) != set(right.files) or int(left["update"]) != last + 1:
            raise ValueError("Different or stale progress files")
        for key in left.files:
            compare_arrays(key, left[key], right[key])
        # Orbax can restore a scalar step as a Python int, NPZ keeps its dtype.
        if int(states[0].step) != int(left["step"]):
            raise ValueError("Progress and optimizer steps differ")
    print(f"Seed {cfg.run.seed}, update {last + 1}: metrics, weights, optimizer, RNG and games match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--prefix", type=Path, help="Run preceding b when b used --continue")
    args = parser.parse_args()
    jax.config.update("jax_platforms", "cpu")
    compare(args.a, args.b, args.prefix)
