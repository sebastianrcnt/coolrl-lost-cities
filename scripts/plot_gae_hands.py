"""Render the fixed hand-strength bins with uv run --with matplotlib."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(folder):
    with (folder / "curve.csv").open() as src:
        rows = list(csv.DictReader(src))
    plt.rcParams.update(
        {
            "font.family": "Sarasa UI K",
            "font.size": 11,
            "text.color": "#192b40",
            "axes.labelcolor": "#192b40",
            "xtick.color": "#405873",
            "ytick.color": "#405873",
        }
    )
    fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharey=True)
    fig.subplots_adjust(top=0.87, bottom=0.093, hspace=0.42, wspace=0.14, left=0.095, right=0.976)
    fig.text(0.037, 0.953, "같은 손패에서 해당 색 원정을 지금 열 확률", fontsize=22, weight="bold")
    fig.text(
        0.037,
        0.923,
        "V4끼리 둔 2,048경기  ·  PPO3000 정책 15개  ·  각 점은 국면과 색의 쌍에 대한 평균",
        fontsize=13,
    )
    palette = ["#0057A4", "#D65D00", "#008572", "#A13777", "#6B5FB4"]
    ticks = [0, 2, 6, 10, 14, 18, 22, 26]
    labels = ["0", "2–5", "6–9", "10–13", "14–17", "18–21", "22–25", "26+"]
    for w in range(4):
        for col, lam in enumerate([50, 60, 97]):
            ax = axes[w, col]
            for seed, (color, mark) in enumerate(zip(palette, "o^sDP", strict=True), 1):
                data = [
                    r
                    for r in rows
                    if (int(r["wagers"]), int(r["lam"]), int(r["seed"])) == (w, lam, seed)
                ]
                x = [ticks.index(int(r["lo"])) for r in data]
                y = [float(r["probability"]) for r in data]
                ax.plot(x, y, color=color, marker=mark, ms=5, lw=1.7, label=f"시드 {seed}")
                for i, r in enumerate(data):
                    if int(r["n"]) < 100:
                        ax.plot(x[i], y[i], color=color, marker=mark, ms=5, mfc="white")
            ax.set(ylim=(-0.02, 1.02), xlim=(-0.2, 7.2))
            ax.set_xticks(range(8), labels, fontsize=9)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(length=0, pad=5)
            ax.grid(axis="y", color="#DDE4EC")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            if not col:
                ax.set_ylabel(f"투자 카드 {w}장", fontsize=13, weight="bold")
            if not w:
                ax.set_title(f"λ = {lam / 100:.2f}", fontsize=15, pad=10, weight="bold")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.984, 0.972),
        ncol=5,
        frameon=False,
        columnspacing=1.25,
    )
    fig.text(0.53, 0.046, "해당 색 숫자 카드의 합", ha="center", fontsize=13, weight="bold")
    fig.text(
        0.037,
        0.014,
        "빈 표식은 표본 100개 미만입니다. 투자 카드가 0장이고 숫자 합이 0이면 해당 색을 열 수 없습니다.",
        color="#405873",
    )
    fig.savefig(folder / "opening-curves.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
