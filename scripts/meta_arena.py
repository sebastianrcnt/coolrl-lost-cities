"""Evaluate learned lambda rules against fixed checkpoints on matched games."""

import csv
import sys
from pathlib import Path

import jax
import numpy as np

from scripts.pure_arena import DEALS, checkpoint, op, play, summarize

RULES = ("global", "progress", "state")


def validate_rule(mode, history):
    """Check lambdas and that each step is consistent with a signed SPSA probe."""
    if len(history) != 50 or not np.array_equal(history["update"], np.arange(10, 501, 10)):
        raise ValueError("Incomplete meta history")
    dims = {"global": 1, "progress": 2, "state": 6}[mode]
    theta = np.array([np.log(4), 0, 0, 0, 0, 0])
    first = np.zeros(6)
    second = np.zeros(6)
    for n, row in enumerate(history, 1):
        lo, avg, hi = (row[k] for k in ("min", "mean", "max"))
        if not 0 < lo <= avg <= hi < 1:
            raise ValueError("Invalid trace decay")
        params = np.array([row[k] for k in ("intercept", "x1", "x2", "x3", "x4", "x5")])
        if mode != "state":
            z = params[0] + params[1] * (row["update"] - 1) / 499
            if not np.allclose([lo, avg, hi], 1 / (1 + np.exp(-z)), atol=1e-6):
                raise ValueError("Unexpected lambda schedule")
        # Each coordinate has one of two possible signed gradients. Check
        # both without depending on libstdc++'s initialization RNG draws.
        grad = np.zeros(6)
        grad[:dims] = (row["plus"] - row["minus"]) / 0.30
        candidates = 0.9 * first + np.array([[0.1], [-0.1]]) * grad
        second = 0.999 * second + 0.001 * grad**2
        proposals = theta + 0.04 * (candidates / (1 - 0.9**n)) / (
            np.sqrt(second / (1 - 0.999**n)) + 1e-8
        )
        pick = np.argmin(abs(proposals - params), axis=0), np.arange(6)
        first, theta = candidates[pick], proposals[pick]
        if not np.allclose(theta, params, atol=1e-5):
            raise ValueError("Unexpected controller update")


def main(root, seed):
    jax.config.update("jax_default_matmul_precision", "highest")
    bank = op.paired_bank(2026122701, DEALS)
    key = jax.random.PRNGKey(2026122702)
    out = root / "arena"
    out.mkdir(exist_ok=True)
    for mode in RULES:
        history = np.genfromtxt(root / mode / "state.bin.lambda.csv", delimiter=",", names=True)
        validate_rule(mode, history)
    with (out / "meta.csv.tmp").open("w") as stream:
        writer = None
        for opponent in ("v4", "v5"):
            for u in (250, 500):
                for mode in ("d80", "d60", *RULES):
                    net, digest = checkpoint(
                        root / mode,
                        60 if mode == "d60" else 80,
                        u,
                        seed,
                        final_update=500 if mode in RULES else 1000,
                    )
                    ok, totals, margin = jax.device_get(play(net, *bank, key, opponent))
                    if not ok or margin.shape != (2 * DEALS,):
                        raise ValueError((mode, opponent, u))
                    if mode == "d80":
                        baseline = margin.copy()
                    gap, half = op.paired_estimate(margin - baseline)
                    result = summarize(totals, margin)
                    np.savez(out / f"{opponent}-{u}-{mode}.npz", totals=totals, margin=margin)
                    row = dict(
                        mode=mode,
                        update=u,
                        opponent=opponent,
                        delta80=gap,
                        delta80_half95=half,
                        **result,
                        sha=digest,
                    )
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    print(opponent, u, mode, result["win"], result["margin"], gap, half)
    (out / "meta.csv.tmp").replace(out / "meta.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
