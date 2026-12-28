"""Compare endgame decisions on paired decks. All deltas are unilateral."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from summarize_finish import ci


def summary(config, output):
    pairs = config["pairs"]
    for name, opp, forced in config["jobs"]:
        if forced:
            continue
        data = []
        for r in range(config["reps"]):
            with np.load(output / f"{name}-vs-{opp}-{r:03d}.npz") as z:
                data.append(dict(z))
        a = {k: np.stack([block[k] for block in data]) for k in data[0]}
        s = a.pop("stats")
        assert s.shape == (config["reps"], 2 * pairs, 12)
        rec = {
            "model": name,
            "rival": opp,
            "n": a["raw"].size,
            "draw_two": s[:, :, 1].sum(),
            "wrong_two": s[:, :, 2].sum(),
            "gap_two": s[:, :, 3].mean(),
            "new_two": s[:, :, 4].sum(),
            "pile_two": s[:, :, 5].sum(),
            "forced": s[:, :, 10].sum(),
        }
        for k, v in a.items():
            rec[k + "_score"] = v.mean()
            rec[k + "_win"] = 100 * (v > 0).mean()
            rec[k + "_gain"] = (v - a["raw"]).mean()
            rec[k + "_half"] = ci(v - a["raw"])
        for tag, k, reference in [
            ("last", "finish", "raw"),
            ("closing", "one", "finish"),
            ("two", "two_stock", "one"),
            ("force", "two_force", "two_stock"),
            ("earlier", "all_rounds", "two_stock"),
            ("two_alone", "two_final_only", "finish"),
            ("all", "all_rounds", "raw"),
        ]:
            d = a[k] - a[reference]
            w = 100 * ((a[k] > 0).astype(float) - (a[reference] > 0))
            rec[tag + "_diff"] = d.mean()
            rec[tag + "_ci"] = ci(d)
            rec[tag + "_wr_diff"] = w.mean()
            rec[tag + "_wr_ci"] = ci(w)
            rec[tag + "_better"] = (d > 0).sum()
            rec[tag + "_worse"] = (d < 0).sum()
        yield rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    records = list(summary(json.loads(args.config.read_text()), args.output))
    with args.output.with_suffix(".csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for r in records:
        print(
            r["model"],
            r["rival"],
            *(
                round(r[k + "_diff"], 3)
                for k in ["last", "closing", "two", "force", "earlier", "all"]
            ),
            "win",
            round(r["all_wr_diff"], 2),
            "two worse",
            r["two_worse"],
        )
