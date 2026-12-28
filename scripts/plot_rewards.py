# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Plot paired match wins for the self-play reward comparison."""

import json
from pathlib import Path

import numpy as np
from plot_behavior import axis, figure, gray, ink, read, rust, save, teal


def main():
    root = Path("runs/archive/2026-12-27-pre-docker/rewards-v1")
    baseline = [r for r in read(root / "reference.jsonl") if r["seed"] == 20270118]
    steps = list(range(250, 3001, 250))
    assert [r["update"] for r in baseline] == steps
    fig = figure(
        "보상을 언제, 어떻게 주느냐에 따라 달라지는 승률",
        "자가대국 학습  ·  지점마다 같은 카드 배치로 2,048경기  ·  확률 선택",
        8,
    )
    groups = [("매 턴 점수 차이", teal, baseline)]
    for key, title, color in [
        ("terminal_margin", "최종 점수 차이", ink),
        ("terminal_win", "최종 승패", rust),
    ]:
        paths = sorted((root / "evaluation").glob(key + "_*.json"))
        rows = [json.loads(p.read_text()) for p in paths]
        assert [r["update"] for r in rows] == steps[: len(rows)]
        groups.append((title, color, rows))
    for i, (name, color, _) in enumerate(groups):
        fig.text(0.07 + i * 0.32, 0.86, "●  " + name, color=color, weight="bold")
    for key, title, y, upper in [
        ("expert4", "Expert v4 상대 승률 (%)", 0.535, 40),
        ("ppo3000", "기존 PPO 3000 상대 승률 (%)", 0.115, 60),
    ]:
        fig.text(0.06, y + 0.267, title, weight="bold")
        ax = axis(
            fig,
            y,
            y + 0.238,
            (180, 3070),
            (0, upper),
            [250, 500, 1000, 1500, 2000, 2500, 3000],
            list(range(0, upper + 1, 10)),
        )
        for j, (_, color, rows) in enumerate(groups):
            if not rows:
                continue
            win, err = 100 * np.array([r[key]["win"] if j else r[key] for r in rows]).T
            x = steps[: len(rows)]
            ax.fill_between(x, win - err, win + err, color=color, alpha=0.09)
            ax.plot(x, win, color=color, marker="o", lw=2, ms=4)
    fig.text(
        0.5,
        0.04,
        "업데이트 횟수  ·  음영은 카드 배치별 95% 신뢰구간",
        ha="center",
        color=gray,
        fontsize=11,
    )
    save(fig, "rewards")


if __name__ == "__main__":
    main()
