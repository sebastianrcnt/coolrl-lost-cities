"""Audit paired training runs and reduce six-way match results by training seed."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from scripts.past.six_arena import NAMES, UPDATES

SEEDS = range(1, 6)
FIXED = ("v4", "v5")


def save(folder, name, rows):
    with (folder / f"{name}.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit(root, seed, name):
    job = root / f"s{seed}-{name}"
    run = job / "run"
    gpu = (job / "gpu").read_text().strip()
    if gpu not in ("3090", "3060"):
        raise ValueError(job)
    if not (job / "ready").exists():
        raise ValueError(job)
    config = dict(
        item.split("=", 1) for item in (run / "config.log").read_text().split() if "=" in item
    )
    if int(config["seed"]) != seed or not np.allclose(
        [float(config[k]) for k in ("gae_lambda", "gamma", "learning_rate", "entropy_coef")],
        [0.6, 1, 0.0003, 0.01],
    ):
        raise ValueError(config)
    lines = (job / "train.log").read_text().splitlines()
    steps = [dict(pair.split("=") for pair in s.split()) for s in lines if s.startswith("update=")]
    if [int(step["update"]) for step in steps] != list(range(1, 1001)) * 2:
        raise ValueError(job)
    errors = sum("sets.dx mismatch" in line for line in lines)
    records = []
    for update in (250, 500, 750, 1000):
        suffix = f".update{update}" if update < 1000 else ""
        a, b = [(run / (prefix + ".bin" + suffix)).read_bytes() for prefix in ("state", "repeat")]
        for data in (a, b):
            if (
                int.from_bytes(data[32:36], "little") != seed
                or int.from_bytes(data[40:44], "little") != update * 128
            ):
                raise ValueError(job)
        records.append(
            dict(
                seed=seed,
                gpu=gpu,
                name=name,
                updates=update,
                identical=a == b,
                sha=hashlib.sha256(a).hexdigest(),
                repeat_sha=hashlib.sha256(b).hexdigest(),
                params=int.from_bytes(a[8:12], "little"),
                seconds=sum(float(s["seconds"]) for s in steps[:update]),
                repeat_seconds=sum(float(s["seconds"]) for s in steps[1000 : 1000 + update]),
                dx_run_errors=errors if name == "concat" else None,
            )
        )
    rc = int((job / "exit").read_text())
    if rc != int(errors > 0 or not records[-1]["identical"]):
        raise ValueError((job, rc))
    return records


def matches(root, hashes):
    for seed in SEEDS:
        group = root / f"s{seed}" / "arena"
        pairs = [(n, o) for n in NAMES for o in FIXED] + list(combinations(NAMES, 2))
        for n, o in pairs:
            for u in UPDATES:
                f = group / f"{n}-{o}-{u}.json"
                r = json.loads(f.read_text())
                if (
                    r["seed"],
                    r["name"],
                    r["opponent"],
                    r["updates"],
                    r["sha"],
                    r["other_sha"],
                ) != (seed, n, o, u, hashes[seed, n, u], hashes.get((seed, o, u))):
                    raise ValueError(f)
                with np.load(f.with_suffix(".npz")) as data:
                    m = data["margin"]
                    if (
                        m.shape != (1024,)
                        or r["margin"] != m.mean()
                        or r["win"] != (m > 0).mean()
                        or r["opens"] != data["totals"][:, 1].sum() / 3072
                    ):
                        raise ValueError(f)
                yield r


def strategy(root, hashes):
    for seed in SEEDS:
        for n in NAMES:
            for u in UPDATES:
                path = root / "strategy" / "test" / f"report-s{seed}-{n}-{u}.json"
                doc = json.loads(path.read_text())
                if doc["identity"] != hashes[seed, n, u]:
                    raise ValueError(path)
                exact = doc["exact"]["final_end"]
                row = dict(
                    seed=seed,
                    name=n,
                    updates=u,
                    sha=doc["identity"],
                    end_mass=exact["scored_mass"],
                    end_error=exact["conditional_mistake"],
                    end_loss=exact["conditional_points"],
                )
                for k, v in doc["exercises"].items():
                    row[k + "_hits"] = v["top1_hits"]
                    row[k + "_sampled"] = v["sampled_rate"]
                for k, v in doc["diagnostics"].items():
                    row[k] = v["value"]
                for k, v in doc["matched"].items():
                    if isinstance(v, list):
                        for part in v:
                            row[k + "_" + part["condition"] + "_delta"] = part["delta"]
                    else:
                        row[k + "_delta"] = v["delta"]
                yield row


def interval(values):
    return mean(values), float(
        t.ppf(0.975, len(values) - 1) * stdev(values) / len(values) ** 0.5
    ) if len(values) > 1 else None


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        s, n, o, u = (r[k] for k in ("seed", "name", "opponent", "updates"))
        if o in FIXED:
            groups[n, o, u, s].append((r["win"], r["margin"]))
        else:
            groups[n, "league", u, s].append((r["win"], r["margin"]))
            groups[o, "league", u, s].append((r["losses"] / r["games"], -r["margin"]))
    fixed = {
        (r["name"], r["opponent"], r["updates"], r["seed"]): r
        for r in rows
        if r["opponent"] in FIXED
    }
    summaries = []
    for u in UPDATES:
        for o in (*FIXED, "league"):
            for n in NAMES:
                item = dict(name=n, opponent=o, updates=u)
                for metric in (
                    "win",
                    "margin",
                    "opens",
                    "all_five",
                    "negative_share",
                    "bonus_round",
                    "wager_cards",
                    "moves_per_round",
                ):
                    vals = []
                    for s in SEEDS:
                        g = groups[n, o, u, s]
                        if len(g) != (5 if o == "league" else 1):
                            raise ValueError((n, o, u, s))
                        if metric in ("win", "margin"):
                            vals.append(mean(x[int(metric == "margin")] for x in g))
                        elif o in FIXED and fixed[n, o, u, s][metric] is not None:
                            vals.append(fixed[n, o, u, s][metric])
                    item[metric], item[metric + "_half95"] = (
                        interval(vals) if vals else (None, None)
                    )
                    if metric == "negative_share":
                        item["seeds_with_opens"] = len(vals) if o in FIXED else None
                summaries.append(item)
    return summaries


def contrasts(rows):
    """Compare policies on the same fixed opponent, pairing by training seed."""
    fixed = {
        (r["name"], r["opponent"], r["updates"], r["seed"]): r
        for r in rows
        if r["opponent"] in FIXED
    }
    for u in UPDATES:
        for o in FIXED:
            for baseline, name in combinations(NAMES, 2):
                item = dict(name=name, baseline=baseline, opponent=o, updates=u)
                for metric in ("win", "margin", "opens"):
                    differences = [
                        fixed[name, o, u, s][metric] - fixed[baseline, o, u, s][metric]
                        for s in SEEDS
                    ]
                    item[metric], item[metric + "_half95"] = interval(differences)
                yield item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    root, out = args.root, args.output
    out.mkdir(exist_ok=True, parents=True)
    checks = [r for seed in SEEDS for name in NAMES for r in audit(root, seed, name)]
    hashes = {(r["seed"], r["name"], r["updates"]): r["sha"] for r in checks}
    save(out, "checkpoints", checks)
    rows = list(matches(root, hashes))
    save(out, "matches", rows)
    save(out, "summary", aggregate(rows))
    save(out, "contrasts", list(contrasts(rows)))
    save(out, "strategy", list(strategy(root, hashes)))
    print(
        sum(r["identical"] for r in checks),
        "of",
        len(checks),
        "identical",
        sum(r["games"] for r in rows),
        "games",
    )


if __name__ == "__main__":
    main()
