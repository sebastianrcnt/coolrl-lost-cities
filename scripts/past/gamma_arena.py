"""Matched, undiscounted three-round evaluations for the Pure D gamma sweep."""

import csv
import sys
from pathlib import Path

import jax
import numpy as np

from scripts.pure_arena import DEALS, checkpoint, op, play, summarize


def conditions(gpu, *, above=False):
    if above:
        lam = {"3090": 80, "3060": 60}[gpu]
        return {lam: (1000, 1001, 1002, 1005, 1010)}
    if gpu == "3090":
        return {80: (1000, 995, 999, 990, 980, 950, 900), 60: (1000, 995, 999)}
    if gpu == "3060":
        return {60: (1000, 990, 980, 950, 900)}
    raise ValueError(gpu)


def load_policy(root, lam, g):
    folder = root / f"{lam}-{g}"
    values = [s for s in (folder / "config.log").read_text().splitlines() if s.startswith("gamma=")]
    if len(values) != 1 or not np.isclose(
        float(values[0].split("=")[1]), g / 1000, rtol=0, atol=1e-6
    ):
        raise ValueError(f"Gamma mismatch in {folder}")
    return checkpoint(folder, lam, 500, final_update=500)


def evaluate(root):
    jax.config.update("jax_default_matmul_precision", "highest")
    bank = op.paired_bank(2026122701, DEALS)
    key = jax.random.PRNGKey(2026122702)
    out = root / "arena"
    above = (root / "above").is_file()
    for opponent in ("v4", "v5"):
        for lam, gammas in conditions(root.name, above=above).items():
            for g in gammas:
                actor, digest = load_policy(root, lam, g)
                ok, totals, margin, actions, steps = jax.device_get(
                    play(actor, *bank, key, opponent, record=True)
                )
                if not ok or margin.shape != (2 * DEALS,):
                    raise ValueError((opponent, lam, g))
                # Only the first 'steps' rows have been written. Padding after
                # an individual match ends is -1, including during later rounds.
                lengths = (actions[: int(steps)] >= 0).sum(axis=0) / 3
                if not np.all((lengths >= 44) & (lengths <= 400)):
                    raise ValueError("Invalid number of moves per round")
                if g == 1000:
                    baseline = margin.copy()
                    base_lengths = lengths.copy()
                gap, half = op.paired_estimate(margin - baseline)
                extra, extra_half = op.paired_estimate(lengths - base_lengths)
                win, win_half = op.paired_estimate(
                    (margin > 0).astype(float) - (baseline > 0).astype(float)
                )
                result = summarize(totals, margin)
                np.savez(
                    out / f"{opponent}-{lam}-{g}.npz", totals=totals, margin=margin, lengths=lengths
                )
                print(opponent, lam, g, result["win"], result["margin"], gap, half)
                yield dict(
                    gpu=root.name,
                    lam=lam / 100,
                    gamma=g / 1000,
                    opponent=opponent,
                    delta_margin=gap,
                    delta_half95=half,
                    delta_win=win,
                    delta_win_half95=win_half,
                    moves_per_round=lengths.mean(),
                    delta_moves=extra,
                    delta_moves_half95=extra_half,
                    **result,
                    sha=digest,
                )


def main(root):
    out = root / "arena"
    out.mkdir(exist_ok=True)
    with (out / "gamma.csv.tmp").open("w") as stream:
        writer = None
        for row in evaluate(root):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
    (out / "gamma.csv.tmp").replace(out / "gamma.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
