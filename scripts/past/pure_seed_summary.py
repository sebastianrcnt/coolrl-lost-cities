"""Combine the original D run and four more training seeds, weighting seeds equally."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from scripts.past.strategy_dashboard import collect, read

ORIGINAL = Path("docs/results/scratchpad/2026-12-30-pure-strategy")
T4 = 2.7764451051977987


def stats(xs):
    if len(xs) != 5 or not all(math.isfinite(x) for x in xs):
        raise ValueError("Expected five finite seed estimates")
    sd = statistics.stdev(xs)
    mean = statistics.mean(xs)
    half = T4 * sd / math.sqrt(5)
    return dict(
        mean=mean, sd=sd, low=mean - half, high=mean + half, minimum=min(xs), maximum=max(xs)
    )


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def seed_rows(root, seed):
    parent = root / f"s{seed}"
    folder = parent / "strategy" if seed else ORIGINAL
    arena = parent / "arena" if seed else ORIGINAL.with_name("2026-12-30-pure-arena")
    pairs = folder / "pairs" if seed else ORIGINAL.with_name("2026-12-30-pure-pairs")
    fixtures = folder / "fixtures" if seed else folder
    if json.loads((folder / "positions.json").read_text()) != json.loads(
        (ORIGINAL / "positions.json").read_text()
    ):
        raise ValueError("Different evaluation positions")
    collect(folder, arena / "matches.csv")
    rows = {}
    for r in read(folder / "checkpoints.csv"):
        lam, step = r["lambda"], int(r["updates"])
        rows[lam, step] = dict(
            seed=seed,
            **{"lambda": lam},
            update=step,
            sha256=r["sha256"],
            completed_games=int(r["matches"]),
            seconds=float(r["train_seconds"]),
        )

    def key(r):
        return rows[f"{float(r['lambda']):.2f}", int(r["update"])]

    for r in read(arena / "matches.csv"):
        target = key(r)
        for name in (
            "win",
            "margin",
            "opens",
            "all_five",
            "negative_share",
            "bonus_round",
            "bonuses",
            "wager_round",
            "wager_cards",
            "wager_expeditions",
            "wager_negative_share",
            "forced_rounds",
        ):
            target[r["opponent"] + "_" + name] = float(r[name]) if r[name] else None
    for r in read(folder / "exact.csv"):
        if r["model"] == "D" and r["test"] == "final_end":
            for name in ("scored_mass", "conditional_mistake", "conditional_points"):
                key(r)[name] = float(r[name]) if r[name] else None
    for r in read(folder / "ending.csv"):
        for name in ("mistake", "points", "top1_mistake", "missed_win"):
            key(r)["fixed_" + name] = float(r[name])
    for r in read(folder / "advanced.csv"):
        if r["model"] == "D":
            key(r)[r["metric"]] = float(r["value"])
    for r in read(folder / "tempo-pairs.csv"):
        if r["model"] == "D":
            key(r)["tempo_delta_" + r["target"]] = float(r["delta"])
    for r in read(folder / "denial-pairs.csv"):
        if r["model"] == "D" and r["condition"] == "cross_subset":
            key(r)["denial_delta"] = float(r["threshold_delta"])
    for r in read(fixtures / "fixtures.csv"):
        if r["model"].startswith("d") and r["template"].endswith("_on"):
            lam, step = r["model"][1:].split("-")
            rows["0." + lam, int(step)][r["template"] + "_both"] = float(r["both_top1_among_ends"])
            rows["0." + lam, int(step)][r["template"] + "_shift"] = float(r["paired_target_shift"])
    for r in read(pairs / "terminal.csv"):
        if r["policy"] == "D":
            for name in ("open", "suboptimal", "points_lost"):
                rows["0." + r["lam"], int(r["update"])]["terminal_" + name] = float(r[name])
    for r in read(pairs / "paired.csv"):
        if (
            r["policy"] == "D"
            and r["from_total"] == "14"
            and r["to_total"] == "26"
            and r["metric"] in ("open", "discard")
        ):
            name = f"hand_{r['metric']}_w{r['from_wagers']}"
            rows["0." + r["lam"], int(r["update"])][name] = float(r["delta"])
    for r in read(folder / "pace.csv"):
        for name in ("stock_fraction", "turns_per_round", "capped_nonempty"):
            key(r)[name] = float(r[name])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    seeds = [seed_rows(args.root, s) for s in range(5)]
    raw = [table[k] for k in sorted(seeds[0]) for table in seeds]
    if len({row["sha256"] for row in raw}) != 120 or any(
        row.keys() != raw[0].keys() for row in raw
    ):
        raise ValueError("Missing or duplicate checkpoint results")
    summary, contrasts = [], []
    for lam, step in sorted(seeds[0]):
        for name in list(raw[0])[4:]:
            values = [t[lam, step][name] for t in seeds]
            present = [v for v in values if v is not None]
            estimates = stats(values) if len(present) == 5 else dict.fromkeys(stats([0] * 5))
            summary.append(
                {"lambda": lam, "update": step, "metric": name, "n": len(present), **estimates}
            )
            if lam != "0.60" and name in {
                "v4_win",
                "v4_margin",
                "v4_opens",
                "v5_win",
                "v5_margin",
                "fixed_mistake",
                "fixed_points",
                "fixed_missed_win",
            }:
                differences = [t["0.60", step][name] - t[lam, step][name] for t in seeds]
                contrasts.append(
                    {
                        "subtract_from_060": lam,
                        "update": step,
                        "metric": name,
                        "positive": sum(d > 0 for d in differences),
                        **stats(differences),
                    }
                )
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output / "seeds.csv", raw)
    write(args.output / "summary.csv", summary)
    write(args.output / "paired.csv", contrasts)


if __name__ == "__main__":
    main()
