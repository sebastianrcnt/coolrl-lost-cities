"""Summarize seed_night trials with comparisons paired by seed and GPU."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


def summarize(root):
    rows = defaultdict(dict)
    controls = {}
    for path in sorted(root.glob("*/spec.json")):
        spec = json.loads(path.read_text())
        suite = spec["suite"]
        control = spec["trials"][0]["name"]
        if controls.setdefault(suite, control) != control:
            raise ValueError("inconsistent baseline")
        scores = path.parent / "arena/scores.jsonl"
        if not scores.exists():
            continue
        for line in scores.read_text().splitlines():
            row = json.loads(line)
            if any(row[k] != spec[k] for k in ("suite", "gpu", "seed")):
                raise ValueError(path)
            key = (suite, row["updates"], row["opponent"], row["name"])
            if row["seed"] in rows[key]:
                raise ValueError("duplicate training seed")
            rows[key][row["seed"]] = row
    for (suite, updates, opponent, name), by_seed in sorted(rows.items()):
        control = controls[suite]
        base = rows.get((suite, updates, opponent, control), {})
        seeds = sorted(base.keys() & by_seed.keys())
        if not seeds:
            continue
        matched = [by_seed[s] for s in seeds]
        gaps = [by_seed[s]["margin"] - base[s]["margin"] for s in seeds]
        n = len(seeds)
        result = dict(
            suite=suite,
            updates=updates,
            opponent=opponent,
            name=name,
            control=control,
            n=n,
            seeds=" ".join(map(str, seeds)),
            repeats_matched=sum(r["identical"] for r in matched),
            delta=mean(gaps),
            half95=t.ppf(0.975, n - 1) * stdev(gaps) / n**0.5 if n > 1 else None,
            improved=sum(d > 0 for d in gaps),
        )
        for field in (
            "margin",
            "win",
            "opens",
            "all_five",
            "negative_share",
            "bonus_round",
            "wager_cards",
            "moves_per_round",
            "last_lambda",
        ):
            values = [r[field] for r in matched if r[field] is not None]
            result[field] = mean(values) if values else None
            if field == "negative_share":
                result["seeds_with_opens"] = len(values)
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    results = list(summarize(root))
    if results:
        with (root / "paired.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
