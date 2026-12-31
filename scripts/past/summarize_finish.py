"""Paired estimates for eval_finish.py. Resample units are original deals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def ci(a):
    pairs = np.asarray(a).reshape(-1, 2, a.shape[-1] // 2).mean(1).ravel()
    return 1.96 * pairs.std(ddof=1) / np.sqrt(len(pairs))


def report(folder, config):
    folder = Path(folder)
    for name, rival, stop in config["jobs"]:
        if stop:
            continue

        def load(mode):
            rows = []
            for rep in range(config["reps"]):
                with np.load(folder / f"{name}-vs-{rival}-{mode}-{rep:03d}.npz") as f:
                    rows.append(dict(f))
            result = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            assert result["margin"].shape == (config["reps"], 2 * config["pairs"])
            return result

        a = load("raw")

        def pct(b):
            return 100 * b.mean()

        g = a["own_gain"]
        rival_gain = a["other_gain"]
        x = a["margin"]
        win = (x > 0).astype(float)
        wg = (x + g > 0) - win
        total = a["own_end"].sum()
        row = dict(
            name=name,
            opponent=rival,
            n=x.size,
            opens=a["opens"].mean() / 3,
            forced=a["forced"].sum(),
            win=pct(win),
            win_ci=100 * ci(win),
            draw=pct(x == 0),
            margin=x.mean(),
            margin_ci=ci(x),
            ends=total,
            ends_pct=100 * total / x.size,
            errors=(g > 0).sum(),
            error_at_end=100 * (g > 0).sum() / total,
            corrected_win=pct(win + wg),
            corrected_margin=(x + g).mean(),
            gain=g.mean(),
            gain_ci=ci(g),
            delta_win=pct(wg),
            delta_win_ci=100 * ci(wg),
            rival_gain=rival_gain.mean(),
            both_margin=(x + g - rival_gain).mean(),
            both_win=pct(x + g - rival_gain > 0),
            sum_gains=(g + rival_gain).mean(),
            sum_ci=ci(g + rival_gain),
            max_loss=g.max(),
            one_left=a["one_left"].sum(),
            declined_stop=a["declined_stop"].sum(),
            risky_open=a["risky_open"].sum(),
            risk=a["risk"].sum(),
        )
        for k in [
            "opening",
            "discard",
            "wager",
            "number",
            "lost_open",
            "lost_discard",
            "lost_wager",
            "lost_number",
            "term_loss_10",
            "term_loss_20",
            "term_loss_40",
        ]:
            row[k] = a[k].sum()
        if [name, rival, True] in config["jobs"]:
            b = load("stop")
            y = b["margin"]
            z = y - (x + g)
            sw = (y > 0).astype(float) - (win + wg)
            assert (b["declined_stop"] == 0).all()
            assert not np.any((a["declined_stop"] == 0) & (z != 0))
            row.update(
                stop_margin=y.mean(),
                stop_win=pct(y > 0),
                stop_delta=z.mean(),
                stop_delta_ci=ci(z),
                stop_win_delta=pct(sw),
                stop_win_ci=100 * ci(sw),
                stop_better=(z > 0).sum(),
                stop_worse=(z < 0).sum(),
                decline_games=(a["declined_stop"] > 0).sum(),
            )
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = json.loads((args.config or args.output.with_suffix(".json")).read_text())
    records = list(report(args.output, config))
    keys = list(dict.fromkeys(k for row in records for k in row))
    with args.output.with_suffix(".csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)
    for r in records:
        print(
            f"{r['name']:>5} {r['opponent']:>5} margin {r['margin']:+6.2f} win {r['win']:5.2f} "
            f"gain {r['gain']:.4f} ±{r['gain_ci']:.4f} wr+{r['delta_win']:.3f} "
            f"errors {r['error_at_end']:.2f}% new {r['opening']}/{r['errors']} "
            f"stop {r.get('stop_delta', 0):+.3f} ±{r.get('stop_delta_ci', 0):.3f}"
        )
