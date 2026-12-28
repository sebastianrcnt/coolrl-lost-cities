"""Construct matched endgame comparisons for native CUDA checkpoints.

The input JSON maps each name to a native path and completed update count.
The four heads correspond to CARD_HEAD=0,1,3,4 respectively. This script
only prepares configurations and aggregates results, never launches a GPU.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from summarize_finish import ci

HEADS = (0, 1, 3, 4)
UPDATES = (500, 1000, 1500)


def save(path, config):
    path.write_text(json.dumps(config, indent=2) + "\n")


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plan(folder, seed, references):
    models = dict(references)
    jobs = []
    for h in HEADS:
        prefix = f"h{h}s{seed}"
        root = Path((folder / f"{prefix}.output").read_text().strip())
        for u in UPDATES:
            file = root / ("state.bin" if u == 1500 else f"state.bin.update{u}")
            assert file.is_file()
            key = f"h{h}u{u}"
            models[key] = [str(file), u]
            rivals = ["v4", key]
            if h:
                rivals.append(f"h0u{u}")
            if u == 1500:
                rivals.extend(["m10", "c65"])
            jobs.extend([key, rival, False] for rival in rivals)
    focal = [f"h{h}u1500" for h in HEADS]
    save(
        folder / f"caps{seed}.json",
        dict(
            models={name: models[name] for name in [*focal, "c65"]},
            games=[[name, rival] for name in focal for rival in ("v4", "c65")],
            cases=[[5, 0], *[[k, w] for w in (44, 8) for k in range(5)]],
            seed=61180411,
            pairs=4096,
            reps=6,
        ),
    )
    save(
        folder / f"games{seed}.json",
        dict(models=models, jobs=jobs, seed=85133001, pairs=4096, reps=8),
    )
    save(
        folder / f"views{seed}.json",
        dict(
            models=models,
            sources=[["m10", "m10"], ["c65", "c65"], ["m10", "v4"], ["c65", "v4"]],
            baseline="h0u1500",
            seed=22040913,
            pairs=4096,
            reps=16,
        ),
    )


def repeats(folder, seed):
    games = json.loads((folder / f"games{seed}.json").read_text())
    views = json.loads((folder / f"views{seed}.json").read_text())
    jobs = []
    models = dict(views["models"])
    for head in HEADS:
        name = f"h{head}u1500"
        path, step = models[name]
        other = Path(path).with_name("repeat.bin")
        if other.read_bytes() == Path(path).read_bytes():
            continue
        models[f"r{head}"] = [str(other), step]
        jobs.extend([[f"r{head}", enemy, False] for enemy in ("v4", name)])
    save(folder / f"repeat{seed}.json", dict(games, models=models, jobs=jobs))
    save(folder / f"stress{seed}.json", dict(views, models=models))


def trial(folder, name, rival, config):
    data = []
    for r in range(config["reps"]):
        with np.load(folder / f"{name}-vs-{rival}-raw-{r:03d}.npz") as f:
            x = f["margin"].astype(np.float64)
            data.append(np.stack([x, x + f["own_gain"], x + f["own_gain"] - f["other_gain"]]))
    return np.stack(data, axis=1)


def contrast(folder, config):
    for name, rival, stop in config["jobs"]:
        if not name.startswith("b") or stop or rival == name:
            continue
        base = "a" + name[1:]
        direct = rival == base
        if rival == "m10" and name == "b10":
            assert np.array_equal(
                trial(folder, name, rival, config), trial(folder, name, base, config)
            )
            continue
        a = trial(folder, name, rival, config)
        b = None if direct else trial(folder, base, rival, config)
        for tag, u, v in [("raw", 0, 0), ("deploy", 1, 0), ("same", 1, 1), ("both", 2, 2)]:
            if direct and tag == "same":
                continue
            d = a[u] if direct else a[u] - b[v]
            win = 100 * (a[u] > 0).astype(float)
            if not direct:
                win -= 100 * (b[v] > 0)
            yield dict(
                update=config["models"][name][1],
                rival="direct" if direct else rival,
                mode=tag,
                n=d.size,
                margin=d.mean(),
                margin_half=ci(d),
                win=win.mean(),
                win_half=ci(win),
            )


def contrasts(folder):
    for name in ["progress", "later"]:
        config = json.loads((folder / f"{name}.json").read_text())
        yield from contrast(folder / name, config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--repeats", type=int)
    args = p.parse_args()
    if args.repeats is not None:
        repeats(args.folder, args.repeats)
    elif args.seed is not None:
        refs = json.loads((args.folder / "base.json").read_text())["models"]
        plan(args.folder, args.seed, refs)
    else:
        write_csv(args.folder / "contrast.csv", contrasts(args.folder))
