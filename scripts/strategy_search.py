"""Bridge the v1 test bank to the F CUDA flat-search evaluator."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.strategy_bench import check_manifest, read, validate

BUDGETS = (0, 32, 128, 512)
QUERY = np.dtype([("obs", "<f4", 501), ("carry", "<i4"), ("mask", "u1", 96)])


def queries(inputs):
    q = np.empty(len(inputs["obs"]), dtype=QUERY)
    for key in q.dtype.names:
        q[key] = inputs[key]
    return q


def merge(folder, n):
    parts = []
    cursor = 0
    files = {int(path.stem.split("-")[1]): path for path in folder.glob("answers-*.bin")}
    for start, path in sorted(files.items()):
        if start != cursor or path.stat().st_size % 64:
            raise ValueError(f"Missing, overlapping or truncated answers at {path}")
        part = np.fromfile(path, dtype="<i4").reshape(-1, 16)
        cursor += len(part)
        parts.append(part)
    if cursor != n:
        raise ValueError(f"Expected {n} answers, got {cursor}")
    answers = np.concatenate(parts)
    return answers[:, :4], answers[:, 4:].reshape(-1, 3, 4)


def decisions(candidates, sums, mask):
    if (
        np.any(candidates < 0)
        or np.any(candidates >= 96)
        or not np.take_along_axis(mask, candidates, 1).all()
        or not np.diff(np.sort(candidates, axis=1), axis=1).all()
    ):
        raise ValueError("Invalid top four")
    ranks = sums.argmax(2)
    return np.column_stack([candidates[:, 0], np.take_along_axis(candidates, ranks, 1)])


def breakdown(cases, natural, moves):
    """Check real menu coverage as well as stock-constrained placement skill."""
    from scripts.strategy_bench import stock_gap

    n, m = len(natural["game"]), len(cases["game"])
    a, free, forced, _ = np.split(moves[cases["inverse"]], [n, n + m, n + 2 * m])
    gap = stock_gap(cases)
    labels = cases["template"]
    views = np.arange(m)
    out = {}
    for j, budget in enumerate(BUDGETS):
        end = free[:, j] % 6 == 0
        optimal = end & (gap[views, free[:, j]] == 0)
        correct = gap[views, forced[:, j]] == 0
        pairs = {}
        for name in ("open", "multiplier", "bonus", "bonus20", "bonus27"):
            off, on = labels == name + "_off", labels == name + "_on"
            pairs[name] = dict(
                units=int(off.sum()),
                free_end_both=int((end[off] & end[on]).sum()),
                free_best_end_both=int((optimal[off] & optimal[on]).sum()),
                forced_correct_both=int((correct[off] & correct[on]).sum()),
            )
        change = a[:, j] != a[:, 0]
        remaining = natural["deck_remaining"]
        stages = {}
        for lo, hi in ((1, 1), (2, 6), (7, 20), (21, 44)):
            rows = (remaining >= lo) & (remaining <= hi)
            stages[f"{lo}-{hi}"] = dict(
                positions=int(rows.sum()),
                changed=int(change[rows].sum()),
                pile=int((a[rows, j] % 6 != 0).sum()),
            )
        out[str(budget)] = dict(
            natural=n,
            changed=int(change.sum()),
            stages=stages,
            pairs=pairs,
            forced_correct=int(correct.sum()),
            forced_loss=int(gap[views, forced[:, j]].sum()),
        )
    return out


def score(inputs, folder, manifest):
    from scripts.strategy_bench import stock_gap

    checkpoint = checkpoint_hash(folder)
    if not np.array_equal(np.fromfile(folder / "queries.bin", QUERY), queries(inputs)):
        raise ValueError("Queries do not match the public test bank")
    candidates, sums = merge(folder, len(inputs["mask"]))
    moves = decisions(candidates, sums, inputs["mask"])
    cases = read(folder / "cases.npz", manifest["case_key"])
    n, m = manifest["natural"], manifest["puzzles"]
    idx = cases["inverse"][n + m : n + 2 * m]
    # On stock-only exercises the chosen move terminates immediately.
    # Check all four candidates at all budgets against the independent scorer.
    gap = stock_gap(cases)
    candidate_gap = np.take_along_axis(gap, candidates[idx], axis=1)
    base = cases["margin"][:, None]
    # Discarding costs zero, so its gap equals the best achievable gain.
    best = gap[:, 6]
    final = base + best[:, None] - candidate_gap
    for i, budget in enumerate(BUDGETS[1:]):
        np.testing.assert_array_equal(sums[idx, i], final * budget)
    np.testing.assert_array_equal(moves[idx, 1:], np.repeat(moves[idx, 1:2], 3, axis=1))
    np.testing.assert_array_equal(gap[np.arange(m), moves[idx, 1]], candidate_gap.min(1))
    natural = read(folder / "natural.npz", manifest["natural_key"])
    detail = breakdown(cases, natural, moves)
    (folder / "breakdown.json").write_text(json.dumps(detail, indent=2) + "\n")
    for i, budget in enumerate(BUDGETS):
        prob = np.eye(96, dtype=np.float32)[moves[:, i]]
        validate(prob, inputs["mask"])
        name = f"f{budget:03d}"
        identity = f"F PPO3000 CUDA {checkpoint} worlds={budget} key=row"
        np.savez_compressed(
            folder / f"pred-{name}.npz", prob=prob, inputs=manifest["inputs"], identity=identity
        )
        print(name, "changed from top1", int((moves[:, i] != moves[:, 0]).sum()))
    np.savez_compressed(folder / "search.npz", candidates=candidates, sums=sums, moves=moves)


def checkpoint_hash(folder):
    hashes = {
        (folder / p.name.replace("answers-", "weights-").replace(".bin", ".txt"))
        .read_text()
        .strip()
        for p in folder.glob("answers-*.bin")
    }
    if len(hashes) != 1:
        raise ValueError("Expected one F checkpoint")
    return hashes.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    manifest = json.loads((folder / "manifest.json").read_text())
    check_manifest(manifest, "test")
    inputs = read(folder / "inputs.npz", manifest["inputs"])
    if args.command == "prepare":
        queries(inputs).tofile(folder / "queries.bin")
    else:
        score(inputs, folder, manifest)


if __name__ == "__main__":
    main()
