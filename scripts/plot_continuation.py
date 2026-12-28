# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Chart the continuation on the original and independent deal banks."""

import json
from pathlib import Path

import numpy as np
from plot_behavior import axis, figure, gray, ink, label, rust, save, teal


def main():
    root = Path("runs/archive/2026-12-27-pre-docker/ppo3000")
    banks = [json.loads((root / name / "results.json").read_text()) for name in ("eval", "confirm")]
    steps = np.array(sorted(map(int, banks[0]["snapshots"])))
    rows = [[bank["snapshots"][str(step)] for step in steps] for bank in banks]
    assert len({b["seed"] for b in banks}) == 2
    assert all(b["deals"] == 4096 for b in banks)
    fig = figure(
        "자가대국을 1,000회 더 하면 어떻게 달라질까?",
        "Expert v3 상대  ·  점마다 8,192경기  ·  세로선은 카드 배치별 95% 신뢰구간",
        7.2,
    )
    fig.text(0.05, 0.83, "PPO 승률 (%)", weight="bold")
    ax = axis(fig, 0.555, 0.79, (1940, 3060), (24.5, 32.5), steps, [25, 27, 29, 31])
    for i, (color, title) in enumerate([(teal, "기존 배치"), (rust, "새 배치")]):
        fig.text(0.55 + 0.20 * i, 0.83, "● " + title, color=color, weight="bold")
        win, err = 100 * np.array([r["win"] for r in rows[i]]).T
        ax.errorbar(
            steps + (i * 2 - 1) * 10, win, yerr=err, color=color, lw=2, capsize=3, marker="o", ms=5
        )
    fig.text(0.05, 0.445, "각자 첫 10턴에 원정에 놓은 8·9·10 (라운드당 장수)", weight="bold")
    ax = axis(fig, 0.14, 0.39, (1940, 3060), (0, 2), steps, [0, 0.5, 1, 1.5, 2])
    for key, name, color in [
        ("high_per_round", "PPO", teal),
        ("rival_high_per_round", "Expert v3", ink),
    ]:
        y = np.mean([[r[key][0] for r in group] for group in rows], axis=0)
        ax.plot(steps, y, color=color, lw=2.5, marker="o", ms=5)
        label(ax, steps[0], y[0], f"{name}  {y[0]:.2f}", color, ha="left")
        label(ax, steps[-1], y[-1], f"{y[-1]:.2f}", color, ha="right")
    fig.text(
        0.5,
        0.035,
        "누적 학습 횟수  ·  아래 그래프는 두 카드 배치 집합의 평균",
        ha="center",
        color=gray,
        fontsize=11,
    )
    save(fig, "continuation")


if __name__ == "__main__":
    main()
