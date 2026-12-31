"""Render paper figures from one_sided_pairs.py CSVs with uv run --with matplotlib."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TYPES = dict(
    open="Opening cost",
    multiplier="Wager multiplier",
    bonus="Bonus vs 10",
    bonus20="Bonus vs 20",
    bonus27="Bonus vs 27",
)
BANKS = dict(v1="v1 test", confirm="Confirmation")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, GREEN, PINK = "#2a78d6", "#008300", "#e87ba4"


def frame(ax):
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xticks=(0, 0.5, 1), yticks=(0, 0.5, 1))
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)


def finish(fig, folder, name):
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=200, facecolor="white")
    plt.close(fig)


def scatter(cells, folder):
    """Every final checkpoint. The shaded corner passes one side but fails matched pairs."""
    pure = [r for r in cells if r["group"] == "pure" and r["update"] == "1000"]
    seen = {r["sha256"] for r in cells if r["group"] == "pure"}
    six = [
        r
        for r in cells
        if r["group"] == "six" and r["update"] == "1000" and r["sha256"] not in seen
    ]
    old = [r for r in cells if r["group"] == "explored"]
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.9), sharex=True, sharey=True)
    for i, (bank, label) in enumerate(BANKS.items()):
        for ax, (kind, title) in zip(axes[i], TYPES.items(), strict=True):
            frame(ax)
            ax.fill_between([0.8, 1.03], -0.03, 0.5, color="#f0efec", linewidth=0)
            ax.plot([0, 1], [0, 1], color="#c3c2b7", linewidth=1)
            for rows, color, marker, size, name in (
                (pure, BLUE, "o", 26, "Pure MLP, 5 seeds x 6 GAE lambdas"),
                (six, GREEN, "s", 30, "Other architectures (partial run)"),
                (old, PINK, "D", 32, "F and Card Head seed 0 (exploratory)"),
            ):
                part = [r for r in rows if (r["bank"], r["type"]) == (bank, kind)]
                ax.scatter(
                    [float(r["concept"]) for r in part],
                    [float(r["pair"]) for r in part],
                    s=size, color=color, marker=marker, edgecolors="white", linewidths=0.7,
                    label=name, zorder=3, clip_on=False,
                )  # fmt: skip
            if i == 0:
                ax.set_title(title, color=INK, fontsize=10)
        axes[i, 0].set_ylabel(f"{label}\nMatched-pair accuracy", color=INK, fontsize=9)
    fig.supxlabel("One-sided accuracy (concept side)", color=INK, fontsize=10, y=0.09)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.19, wspace=0.12, hspace=0.14)
    finish(fig, folder, "one-sided-vs-pair")


def training(cells, folder):
    """Pure lambda 0.60. Thin lines are training seeds, thick lines their means."""
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.9), sharex=True, sharey=True)
    steps = (250, 500, 750, 1000)
    for i, (bank, label) in enumerate(BANKS.items()):
        for ax, (kind, title) in zip(axes[i], TYPES.items(), strict=True):
            frame(ax)
            ax.set(xlim=(210, 1040), xticks=steps)
            ax.tick_params(axis="x", labelsize=8)
            for key, color, name in (
                ("concept", BLUE, "One-sided accuracy (concept side)"),
                ("flipped", GREEN, "Accuracy on the other side"),
                ("pair", PINK, "Matched-pair accuracy"),
            ):
                lines = []
                for seed in range(5):
                    found = {
                        int(r["update"]): float(r[key])
                        for r in cells
                        if (r["group"], r["bank"], r["type"], r["lam"], r["seed"])
                        == ("pure", bank, kind, "60", str(seed))
                    }
                    lines.append([found[u] for u in steps])
                    ax.plot(steps, lines[-1], color=color, linewidth=0.7, alpha=0.4)
                mean = [sum(v) / 5 for v in zip(*lines, strict=True)]
                ax.plot(steps, mean, color=color, linewidth=2, marker="o", ms=4.5, label=name)
            if i == 0:
                ax.set_title(title, color=INK, fontsize=10)
        axes[i, 0].set_ylabel(f"{label}\nAccuracy", color=INK, fontsize=9)
    fig.supxlabel("PPO updates", color=INK, fontsize=10, y=0.09)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.19, wspace=0.12, hspace=0.14)
    finish(fig, folder, "training")


def bounds(cells, folder):
    """Pure lambda 0.60 at PPO1000. Bars show every pair score the two sides allow."""
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.9), sharex=True, sharey=True)
    for i, (bank, label) in enumerate(BANKS.items()):
        for ax, (kind, title) in zip(axes[i], TYPES.items(), strict=True):
            frame(ax)
            ax.set(xlim=(-0.6, 4.6), xticks=range(5))
            ax.grid(visible=False, axis="x")
            rows = sorted(
                (
                    r
                    for r in cells
                    if (r["group"], r["bank"], r["type"], r["lam"], r["update"])
                    == ("pure", bank, kind, "60", "1000")
                ),
                key=lambda r: int(r["seed"]),
            )
            get = {
                k: [float(r[k]) for r in rows]
                for k in ("concept", "pair", "pair_floor", "minimum", "independent", "chance_pair")
            }
            height = [hi - lo for lo, hi in zip(get["pair_floor"], get["minimum"], strict=True)]
            ax.bar(
                range(5), height, bottom=get["pair_floor"], width=0.5, color="#d9d8d2",
                label="Arithmetically possible pair scores",
            )  # fmt: skip
            ax.hlines(
                get["independent"], [x - 0.33 for x in range(5)], [x + 0.33 for x in range(5)],
                color=GREEN, linewidth=2, label="Expected if sides were independent",
            )  # fmt: skip
            ax.axhline(
                get["chance_pair"][0], color=MUTED, linewidth=1, linestyle=":",
                label="Uniform legal choice",
            )  # fmt: skip
            ax.scatter(range(5), get["concept"], color=BLUE, s=26, zorder=3, label="One-sided")
            ax.scatter(
                range(5), get["pair"], color=PINK, marker="D", s=26, zorder=4, edgecolors="white",
                linewidths=0.7, label="Matched pair",
            )  # fmt: skip
            if i == 0:
                ax.set_title(title, color=INK, fontsize=10)
        axes[i, 0].set_ylabel(f"{label}\nAccuracy", color=INK, fontsize=9)
    fig.supxlabel("Training seed", color=INK, fontsize=10, y=0.09)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=5, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.19, wspace=0.12, hspace=0.14)
    finish(fig, folder, "pair-bounds")


def stay(folder):
    """Pure lambda 0.60 at PPO1000. Dots are training seeds, bars their means."""
    with (folder / "stay-cells.csv").open() as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if (r["group"], r["lam"], r["update"]) == ("pure", "60", "1000")
        ]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for j, (key, color, name) in enumerate(
        (
            ("switch_correct_change", PINK, "Switch pairs: both answers right"),
            ("switch_changed", BLUE, "Switch pairs: any change of move"),
            ("stay_changed", GREEN, "Stay pairs: unnecessary change"),
        )
    ):
        for x, kind in enumerate(TYPES):
            values = [float(r[key]) for r in rows if r["type"] == kind]
            at = x + (j - 1) * 0.26
            ax.scatter(
                [at] * len(values), values, color=color, s=20, alpha=0.6, linewidths=0,
                label=name if x == 0 else None,
            )  # fmt: skip
            ax.hlines(sum(values) / len(values), at - 0.1, at + 0.1, color=color, linewidth=2.5)
    ax.set_xticks(range(5), TYPES.values())
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("Share of 160 pairs", color=INK, fontsize=9)
    ax.tick_params(colors=MUTED, length=0, labelsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    finish(fig, folder, "switch-stay")


def main():
    folder = Path(sys.argv[1])
    with (folder / "cells.csv").open() as stream:
        cells = list(csv.DictReader(stream))
    scatter(cells, folder)
    training(cells, folder)
    bounds(cells, folder)
    stay(folder)


if __name__ == "__main__":
    main()
