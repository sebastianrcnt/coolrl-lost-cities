"""Build a portable HTML report from eval_growth.py results."""
import argparse
import json
from pathlib import Path

import numpy as np


def estimate(x):
    pairs = x.reshape(2, 4096).mean(axis=0)
    return [round(float(v), 4) for v in (pairs.mean(), 1.96 * pairs.std(ddof=1) / 64)]


def series(values):
    # A rolling 2,000-update difference, expressed per 1,000 updates.
    rates = (values[4:] - values[:-4]) / 2
    return dict(
        scores=list(map(estimate, values)),
        rates=list(map(estimate, rates)),
        shift=estimate(rates[-1] - rates[1]),
    )


def crossplay(matches):
    report = {}
    for a in range(1000, 10001, 500):
        for b in range(500, a, 500):
            with np.load(matches / f"{a}-{b}.npz") as pair:
                lead, stats = pair["lead"], pair["stats"]
            if lead.shape != (8192,) or stats.shape != (8192, 10):
                raise ValueError((a, b))
            if not (stats[:, 0] == 3).all() or not (stats[:, 8] >= 132).all():
                raise ValueError("Incomplete rounds")
            points = stats[:, 7]
            for x, y, diff, score, col in (
                (a, b, lead, points, 1),
                (b, a, -lead, points - lead, 9),
            ):
                report[f"{x}-{y}"] = dict(
                    wins=int((diff > 0).sum()),
                    draws=int((diff == 0).sum()),
                    win=estimate(100.0 * (diff > 0)),
                    lead=estimate(diff),
                    points=round(float(score.mean()), 4),
                    opened=round(float(stats[:, col].mean() / 3), 4),
                    length=round(float(stats[:, 8].mean() / 3), 4),
                )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matches", type=Path)
    p.add_argument("html", type=Path)
    p.add_argument("--crossplay", type=Path)
    args = p.parse_args()
    rows = []
    for step in range(500, 10001, 500):
        with np.load(args.matches / f"{step}.npz") as archive:
            rows.append(dict(archive))
    result = {}
    for bot in rows[0]:
        lead = np.stack([row[bot] for row in rows]).astype(float)
        if lead.shape != (20, 8192) or not np.isfinite(lead).all():
            raise ValueError(bot)
        result[bot] = dict(win=series(100.0 * (lead > 0)), lead=series(lead))
    template = Path(__file__).with_name("growth.html").read_text()
    if args.crossplay:
        panel = Path(__file__).with_name("crossplay.html").read_text()
        panel = panel.replace("__PAIRS__", json.dumps(crossplay(args.crossplay)))
        template = template.replace("<!--CROSSPLAY-->", panel)
    args.html.write_text(template.replace("__DATA__", json.dumps(result).replace("<", r"\u003c")))
    for bot, data in result.items():
        w, m = data["win"], data["lead"]
        print(bot, w["scores"][-1], m["scores"][-1], w["rates"][1], w["rates"][-1], w["shift"])


if __name__ == "__main__":
    main()
