# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Render the paired robustness results and the follow-up experiment."""

import json
from pathlib import Path
import numpy as np
from plot_behavior import figure, gray, rust, teal, save, ink


def scores(name):
    return json.loads((Path("runs/archive/2026-12-27-pre-docker/robust") / name / "results.json").read_text())["scores"]


def comparison():
    fig = figure(
        "추가 학습의 효과는 상대에 따라 달랐다",
        "2,000회 모델과 1,000회 모델의 평균 점수 차이 변화  ·  가로선은 95% 신뢰구간",
        5.1,
    )
    ax = fig.add_axes([0.26, 0.21, 0.68, 0.52])
    ax.set(
        yticks=[2, 1, 0],
        yticklabels=["버리기만 함", "덱에서만 가져옴", "버린 카드 선호"],
        xticks=[-20, -10, 0, 10],
        ylim=(-0.5, 2.55),
        xlim=(-21, 18),
    )
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", color="#e0e9e8")
    ax.axvline(0, color=gray, lw=1.2)
    ax.spines[:].set_visible(False)
    for j, (name, color, label) in enumerate(
        [("panel", teal, "본 평가"), ("confirm", rust, "새 카드로 재확인")]
    ):
        d = scores(name)
        fig.text(0.28 + 0.26 * j, 0.79, "● " + label, color=color, weight="bold")
        for i, bot in enumerate(["discard", "racer", "staller"]):
            x, err = d["2000_first_" + bot]["change"]
            y = 2 - i + 0.16 - 0.32 * j
            ax.errorbar(x, y, xerr=err, fmt="o", color=color, lw=2.3, capsize=4)
            ax.text(
                x + (err + 1 if x < 0 else -err - 1),
                y,
                f"{x:+.1f}",
                ha="left" if x < 0 else "right",
                va="center",
                color=color,
                weight="bold",
            )
    fig.text(0.26, 0.046, "← 1,000회 모델 우세", color=gray)
    fig.text(0.94, 0.046, "2,000회 모델 우세 →", ha="right", color=gray)
    save(fig, "opponents")


def stall():
    fig = figure(
        "덱이 줄지 않을 때만 선택을 바꿔 봤다",
        "버린 카드를 선호하는 봇과 대전  ·  각 조건에서 24,576라운드",
        5.3,
    )
    control = scores("control")
    deck = scores("deck")
    for j, u in enumerate((1000, 2000)):
        x = np.array(
            [
                control[f"{u}_first_staller"]["forced"],
                control[f"{u}_sample_staller"]["forced"],
                deck[f"{u}_deck8_staller"]["forced"],
            ]
        )
        ax = fig.add_axes([0.31, 0.56 - j * 0.40, 0.61, 0.235])
        fig.text(
            0.05,
            0.82 - j * 0.40,
            f"학습 {u:,}회  ·  400턴 제한에 걸린 라운드",
            weight="bold",
            color=ink,
        )
        ax.barh([2, 1, 0], x, height=0.54, color=[rust, gray, teal])
        ax.set(
            yticks=[2, 1, 0],
            yticklabels=["1순위만 선택", "확률대로 선택", "8턴 후 덱에서 가져옴"],
            xlim=(0, 1140),
            xticks=[],
            ylim=(-0.55, 2.55),
        )
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
        ax.axvline(0, color=gray, lw=1)
        for y, value in zip([2, 1, 0], x, strict=True):
            ax.text(value + 15, y, f"{value}회", va="center", weight="bold")
    fig.text(
        0.05,
        0.032,
        "8턴 연속 덱이 줄지 않으면 다음 자기 차례에만 덱에서 한 장을 가져온다.",
        color=gray,
        fontsize=12,
    )
    save(fig, "stall_rule")


if __name__ == "__main__":
    comparison()
    stall()
