"""Score one bank without mixing policies or treating correlated plies as IID."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.strategy_advanced import AdvancedSuite
from scripts.strategy_exact import evaluate


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def policies(root, data, lambdas, updates):
    mask = data["mask"]
    yield "uniform", "", "", mask / mask.sum(axis=1, keepdims=True), {}
    yield "v4", "", "", np.eye(96, dtype=np.float32)[data["action"]], {}
    bank = digest(root / "positions.npz")
    for lam in lambdas:
        for update in updates:
            path = root / f"d{lam}-{update}.npy"
            meta = json.loads(path.with_suffix(".json").read_text())
            if meta["positions_sha256"] != bank or digest(path) != meta["probability_sha256"]:
                raise ValueError(f"Inputs changed since inference for {path}")
            meta.pop("checkpoint")
            yield "D", f"{lam / 100:.2f}", update, np.load(path, mmap_mode="r"), meta


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def ending_exercise(data, manifest, checkpoints):
    """Require a stock draw before softmax to weight every position equally."""
    import jax

    from lost_cities_jax.native import load_native
    from scripts.strategy_data import check_native, predict_all

    jax.config.update("jax_default_matmul_precision", "highest")
    selected = (data["round"] == 2) & (data["deck_remaining"] == 1)
    trial = {k: v[selected] for k, v in data.items()}
    trial["mask"] &= np.arange(96) % 6 == 0
    if not trial["mask"][np.arange(selected.sum()), trial["action"]].all():
        raise ValueError("Reference did not always take the last stock card")
    for row in manifest:
        step = row["update"]
        name = "state.bin" if step == 1000 else f"state.bin.update{step}"
        path = checkpoints / f"d{row['lambda'].split('.')[1]}" / name
        if digest(path) != row["checkpoint_sha256"]:
            raise ValueError(f"Different checkpoint for ending exercise {path}")
        net, _ = load_native(path)
        prob = predict_all(net, trial)
        check_native(path.read_bytes(), trial, prob)
        scores = {s["test"]: s for s in evaluate(trial, prob)}
        end = scores["final_end"]
        stakes = scores["final_end_win_at_stake"]
        missed = scores["final_end_missed_win"]
        yield {
            "lambda": row["lambda"],
            "update": step,
            "positions": end["positions"],
            "mistake": end["mistake_mass"],
            "points": end["points_lost"],
            "top1_mistake": end["top1_mistake"],
            "top1_points": end["top1_points"],
            "stakes": stakes["positions"],
            "missed_win": missed["scored_mass"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/strategy-d"))
    parser.add_argument("--out", type=Path, default=Path("runs/tmp/strategy-d/scores"))
    parser.add_argument("--ending-exercise", type=Path, metavar="CHECKPOINTS")
    parser.add_argument("--lambdas", type=int, nargs="+", default=[50, 60, 70, 80, 90, 97])
    parser.add_argument("--updates", type=int, nargs="+", default=[250, 500, 750, 1000])
    args = parser.parse_args()
    data = dict(np.load(args.root / "positions.npz"))
    suite = AdvancedSuite(data)
    exact, advanced, manifest = [], [], []
    for model, lam, u, prob, meta in policies(args.root, data, args.lambdas, args.updates):
        key = {"model": model, "lambda": lam, "update": u}
        if meta:
            manifest.append({**key, **meta})
        advanced.extend({**key, **row} for row in suite.evaluate(prob))
        for row in evaluate(data, prob):
            # An all-tied policy has no meaningful greedy choice.
            if model == "uniform":
                row = {k: None if k.startswith("top1_") else v for k, v in row.items()}
            exact.append({**key, **row})
        print(key, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("exact", exact), ("advanced", advanced), ("manifest", manifest)]:
        write_csv(args.out / f"{name}.csv", rows)
    if args.ending_exercise:
        write_csv(
            args.out / "ending.csv", list(ending_exercise(data, manifest, args.ending_exercise))
        )


if __name__ == "__main__":
    main()
