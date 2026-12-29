"""Make an offline final-move exercise. No player responses leave the browser."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.strategy_exact import _play_gain


def task(data, i, policies):
    hand = data["hand"][i]
    colors = hand // 12
    length, wagers = data["length"][i], data["wagers"][i]
    rank = np.where(hand % 12 < 3, 0, hand % 12 - 1)
    gain = _play_gain(length[colors], wagers[colors], rank)
    legal = data["mask"][i, ::6]
    values = np.column_stack([gain, np.zeros_like(gain)]).ravel()
    best = values[legal].max()
    answers = {}
    for key, prob in policies.items():
        p = prob[i, ::6]
        if not p[legal].sum() > 0:
            raise ValueError("No closing move support")
        pick = int(np.where(legal, p, -1).argmax())
        answers[key] = [pick, int(best - values[pick])]
    return {
        "id": int(i),
        "cards": hand.tolist(),
        "board": np.flatnonzero(data["loc"][i] == 1).tolist(),
        "gains": [int(x) if ok else None for x, ok in zip(values, legal, strict=True)],
        "best": int(best),
        "answers": answers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/strategy-d/fixtures"))
    parser.add_argument("--lambdas", nargs="+", type=int, default=[50, 60, 70, 80, 90, 97])
    args = parser.parse_args()
    data = dict(np.load(args.root / "positions.npz"))
    models = {
        f"λ {lam / 100:.2f}": np.load(args.root / f"d{lam}-1000-end.npy")
        for lam in args.lambdas
    }
    models["V4"] = np.eye(96)[data["action"]]
    rng = np.random.default_rng(20261230)
    indices = np.concatenate([
        rng.choice(np.flatnonzero(data["template"] == label), 3, replace=False)
        for label in np.unique(data["template"])
    ])
    cases = [task(data, i, models) for i in rng.permutation(indices)]
    template = Path(__file__).with_suffix(".html").read_text()
    output = args.root / "quiz.html"
    output.write_text(template.replace("__CASES__", json.dumps(cases, ensure_ascii=False)))
    print(output)


if __name__ == "__main__":
    main()
