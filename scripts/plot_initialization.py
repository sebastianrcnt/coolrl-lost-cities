# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Plot frozen self-play and cross-play results at matched updates."""

import json
from pathlib import Path

from plot_behavior import axis, figure, gray, ink, read, rust, save, teal


def main():
    root = Path("runs/archive/2026-12-27-pre-docker/opening-init")
    fig = figure(
        "처음에 여는 원정 수를 바꾸면 어떻게 될까?",
        "위는 같은 모델끼리의 원정 수, 아래는 Expert v4 상대 승률이다.",
        8.2,
    )
    groups = [
        ("control", "대조군", ink),
        ("moderate", "3.53개로 시작", teal),
        ("low", "1.54개로 시작", rust),
    ]
    for i, (_, name, color) in enumerate(groups):
        fig.text(0.08 + i * 0.30, 0.86, "●  " + name, color=color, weight="bold")
    fig.text(0.05, 0.80, "평균 원정 수 (개)", weight="bold")
    a = axis(fig, 0.545, 0.77, (-50, 3050), (-0.1, 5.2), range(0, 3001, 500), range(6))
    fig.text(0.05, 0.435, "Expert v4 상대 승률 (%)", weight="bold")
    b = axis(
        fig,
        0.12,
        0.40,
        (190, 3060),
        (0, 45),
        [250, 500, 1000, 1500, 2000, 2500, 3000],
        [0, 10, 20, 30, 40],
    )
    data = read(root / "frozen.jsonl")
    for key, _, color in groups:
        points = sorted((r["update"], r["mean"]) for r in data if r["arm"] == key)
        if points:
            a.plot(*zip(*points, strict=True), color=color, marker="o", ms=3.5, lw=2)
        rows = [
            json.loads(p.read_text()) for p in sorted((root / "evaluation").glob(key + "_*.json"))
        ]
        b.plot(
            [r["update"] for r in rows],
            [100 * r["expert"]["win"][0] for r in rows],
            color=color,
            marker="o",
            ms=4,
            lw=2,
        )
    fig.text(
        0.5,
        0.045,
        "업데이트 횟수  ·  지점마다 자가대국 2,048경기와 Expert전 2,048경기",
        ha="center",
        color=gray,
        fontsize=11,
    )
    save(fig, "initialization")


if __name__ == "__main__":
    main()
