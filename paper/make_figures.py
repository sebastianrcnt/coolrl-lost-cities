"""Draw the overview figure of the paper from the committed results.

uv run --with matplotlib python paper/make_figures.py
"""

import collections
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import lcss22  # noqa: E402

RESULTS = ROOT / "docs/results/2027-01-02-lcss-v2.2"
SWEEP = {
    "ppo01": "0.01",
    "ppo02": "0.02",
    "ppo05": "0.05",
    "ppo10": "0.1",
    "ppo20": "0.2",
    "ppo40": "0.4",
    "anneal10": "0.1→0.01",
    "anneal20": "0.2→0.01",
}
OFFSET = {"0.2": (-7, 8), "0.4": (8, 6)}
BLUE, RED, GRAY = "#24476f", "#b3462f", "#8c8c8c"


def half(values):
    return t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / len(values) ** 0.5


def strength(ax):
    groups = collections.defaultdict(list)
    with (RESULTS / "entropy-sweep.csv").open() as f:
        for r in csv.DictReader(f):
            if r["setting"] in SWEEP and r["update"] == "1000" and r["v4_best"]:
                groups[r["setting"]].append((float(r["v4_best"]), float(r["pairs"])))
    for name, label in SWEEP.items():
        win, pairs = np.array(groups[name]).T
        color = RED if label == "0.2" else BLUE
        ax.scatter(win, pairs, s=9, color=color, alpha=0.3, lw=0)
        ax.errorbar(
            win.mean(), pairs.mean(), half(pairs), half(win), fmt="o", ms=4, color=color, lw=1
        )
        if label in OFFSET:
            ax.annotate(
                f"entropy {label}",
                (win.mean(), pairs.mean()),
                OFFSET[label],
                textcoords="offset points",
                ha="right" if label == "0.2" else "left",
                color=color,
            )
    ax.annotate("all other settings", (83.4, 24), (76.5, 10), color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))  # fmt: skip
    ax.axhline(100, color=GRAY, lw=1, ls="--")
    ax.text(69.3, 94, "V4, V5, and search: 100%", color="#555555", va="top")
    ax.set(xlim=(69, 87), ylim=(0, 105), xlabel="Win rate vs. V4 (%)")
    ax.set_ylabel("Last-card pairs solved (%)")
    ax.set_title("(a) Stronger settings do not score higher", loc="left")


def sides(ax):
    items = lcss22.load()["items"]
    picks = json.loads((RESULTS / "picks.json").read_text())["picks"]
    mine = np.array([v for k, v in picks.items() if k.startswith("noattn1k-")])
    right = mine == np.array([i["answer"] for i in items])
    at = collections.defaultdict(dict)
    for k, item in enumerate(items):
        at[item["type"], item["set"]][item["view"]] = k
    names = {
        "bonus": "Eight-card\nbonus",
        "wager": "Wager\nmultiplier",
        "late_open": "Late\nopening",
    }
    for x, kind in enumerate(names):
        views = np.array([[v[0], v[1]] for (k, _), v in at.items() if k == kind])
        hit = right[:, views]
        for shift, value, color in (
            (-0.2, 100 * hit.mean(), GRAY),
            (0.2, 100 * hit.all(2).mean(), BLUE),
        ):
            ax.bar(x + shift, value, 0.36, color=color)
            ax.text(x + shift, value + 2, f"{value:.0f}", ha="center")
    ax.bar(0, 0, color=GRAY, label="each question alone")
    ax.bar(0, 0, color=BLUE, label="both questions of a pair")
    ax.legend(frameon=False, loc="upper left")
    ax.set_xticks(range(3), names.values())
    ax.set(ylim=(0, 105), ylabel="Color Uniform, correct (%)")
    ax.set_title("(b) Single questions hide the gap", loc="left")


def main():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=300)
    strength(axes[0])
    sides(axes[1])
    fig.tight_layout(w_pad=2)
    for kind in ("pdf", "png"):
        fig.savefig(ROOT / "paper" / f"fig1_overview.{kind}")


if __name__ == "__main__":
    main()
