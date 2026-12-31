# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Plot the 19 saved policies from the instrumented self-play run."""

import json
from pathlib import Path

import numpy as np
from plot_behavior import axis, figure, gray, ink, label, rust, save, teal


def main():
    results = json.loads(Path("runs/archive/2026-12-27-pre-docker/robust/series-sample/results.json").read_text())
    steps = sorted(map(int, results["paths"]))

    def values(bot, key):
        return np.array([results["scores"][f"{u}_sample_{bot}"][key] for u in steps])

    x = np.log1p(steps)
    ticks = [0, 2, 5, 10, 25, 50, 100, 250, 500, 1000]
    fig = figure(
        "어떤 상대부터 이기기 시작했을까?",
        "확률 선택 · 상대별 승률 (%)  ·  점 하나는 8,192경기  ·  초반을 넓게 표시",
        6,
    )
    ax = axis(fig, 0.16, 0.73, (0, x[-1]), (-3, 104), np.log1p(ticks), [0, 25, 50, 75, 100])
    ax.set_xticklabels(ticks, fontsize=11)
    ax.axhline(50, color=gray, ls="--", lw=1)
    for i, (bot, name, c, marker) in enumerate(
        [
            ("staller", "버린 카드 선호", "#765789", "s"),
            ("discard", "버리기만 함", "#966919", "^"),
            ("racer", "덱에서만 뽑음", teal, "D"),
            ("expert", "Expert", rust, "o"),
        ]
    ):
        win = 100 * values(bot, "win")
        ax.plot(x, win, marker=marker, color=c, ms=5, lw=2.3, clip_on=False, label=name)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.49, 1.015),
        ncol=4,
        frameon=False,
        handlelength=1.25,
        handletextpad=0.4,
        columnspacing=1.15,
        fontsize=11.5,
        labelcolor="linecolor",
    )
    fig.text(
        0.5,
        0.035,
        "누적 학습 횟수  ·  가로축은 log(1 + 학습 횟수)",
        ha="center",
        color=gray,
        fontsize=11.5,
    )
    save(fig, "series_sample")
    fig = figure(
        "Expert를 상대로 본전은 언제 찾았을까?",
        "확률 선택 · 경기당 평균 점수  ·  두 선의 차이가 PPO의 평균 점수 차이",
        5.6,
    )
    ax = axis(
        fig, 0.17, 0.78, (0, 1000), (-85, 54), [0, 100, 250, 500, 750, 1000], [-75, -50, -25, 0, 25, 50]
    )
    ax.axhline(0, color=ink, lw=1, ls="--")
    use = np.array(steps) >= 50
    for key, c, name, marker in [("rival", rust, "Expert", "s"), ("points", teal, "PPO", "o")]:
        y = values("expert", key)
        ax.plot(np.array(steps)[use], y[use], marker=marker, lw=2.5, ms=5, color=c, clip_on=False)
        label(ax, 1000, y[-1], f"{name}  {y[-1]:.1f}점", color=c, ha="right", dy=12)
    ax.axvspan(250, 500, color=teal, alpha=0.07)
    ax.text(375, -33, "250~500회 사이에\n평균 점수 역전", ha="center", color=teal, fontsize=12)
    fig.text(0.5, 0.035, "누적 학습 횟수  ·  50회부터 표시", ha="center", color=gray)
    save(fig, "expert_scores_sample")


if __name__ == "__main__":
    main()
