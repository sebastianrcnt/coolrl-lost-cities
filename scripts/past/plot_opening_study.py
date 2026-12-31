# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Figures for the opening study. Run from the repository root."""

import json
from pathlib import Path

import numpy as np
from plot_behavior import axis, figure, gray, ink, label, rust, save, teal

ROOT = Path("runs/archive/2026-12-27-pre-docker/openstudy")


def read(rel):
    return json.loads((ROOT / rel).read_text())


def learning():
    xs = np.arange(250, 3001, 250)
    wins, err = (
        100 * np.array([read(f"versus_regular/cards_{x:04d}.json")["regular"]["win"] for x in xs]).T
    )
    rates = 100 * np.array(
        [read(f"self/cards_{x:04d}_20270211.json")["5"]["three_four"] for x in xs]
    )
    fig = figure(
        "기본형을 앞선 뒤에도 원정 선택은 계속 바뀌었다",
        "카드별 정보를 연결한 모델  ·  첫 번째 학습 시드  ·  가로축은 업데이트 횟수",
        6.1,
    )
    fig.text(0.07, 0.798, "●  기본형 3,000회 상대 승률", weight="bold", color=teal)
    fig.text(0.54, 0.798, "●  자가대국 3~4색 비율", weight="bold", color=rust)
    a = axis(
        fig,
        0.19,
        0.74,
        (185, 3075),
        (0, 80),
        [250, 750, 1250, 1750, 2250, 2750, 3000],
        [0, 20, 40, 50, 60, 80],
    )
    a.set_yticklabels(["0%", "20", "40", "50", "60", "80"])
    a.axhline(50, lw=1.1, color=gray, ls="--")
    a.fill_between(xs, wins - err, wins + err, color=teal, alpha=0.13, linewidth=0)
    a.plot(xs, wins, color=teal, marker="o", ms=5, lw=2.5)
    a.plot(xs, rates, color=rust, marker="o", ms=5, lw=2.5)
    label(a, 750, wins[2], f"{wins[2]:.1f}%", color=teal, dy=12)
    label(a, 750, rates[2], f"{rates[2]:.1f}%", color=rust, dy=-22)
    label(a, 3000, wins[-1], f"{wins[-1]:.1f}%", color=teal, dy=11, ha="right")
    label(a, 3000, rates[-1], f"{rates[-1]:.1f}%", color=rust, dy=-23, ha="right")
    fig.text(
        0.5,
        0.052,
        "지점마다 직접 대전 2,048경기와 자가대국 2,048경기  ·  음영은 승률의 95% 신뢰구간",
        ha="center",
        color=gray,
        fontsize=11,
    )
    save(fig, "opening_learning")


def sensitivity():
    fig = figure(
        "같은 모델이 네 번째부터 더 자주, 또는 덜 열게 한다면?",
        "가중치를 고정하고 개시 행동의 선택 확률만 조정했다. 상대는 원래대로 둔다.",
        6.2,
    )
    levels = ["4_-32", "4_-8", "4_-4", "4_-2", "natural", "4_2", "4_4"]
    a = axis(fig, 0.22, 0.755, (-0.28, 6.28), (15, 80), range(7), [20, 30, 40, 50, 60, 70, 80])
    a.set_xticklabels(["−32", "−8", "−4", "−2", "원래", "＋2", "＋4"])
    a.set_yticklabels(["20%", "30", "40", "50", "60", "70", "80"])
    a.axvline(4, color=gray, ls="--", lw=1)
    for i, (opp, name, color) in enumerate(
        [("regular", "기본형", teal), ("expert4", "Expert v4", ink), ("cards", "같은 모델", rust)]
    ):
        fig.text(0.1 + 0.3 * i, 0.805, "●  " + name + " 상대", color=color, weight="bold")
        rows = read(f"bias/cards_{opp}_20270301_2048.json")
        win, err = 100 * np.array([rows[k]["win"] for k in levels]).T
        a.errorbar(
            range(7), win, yerr=err, fmt="o-", color=color, lw=2, ms=5, elinewidth=1, capsize=3
        )
    fig.text(
        0.5,
        0.108,
        "개시 행동의 로그 가중치 변화량  ·  왼쪽일수록 덜 열고 오른쪽일수록 더 연다",
        ha="center",
        color=gray,
        fontsize=11,
    )
    fig.text(
        0.5,
        0.05,
        "세로축은 3라운드 경기 승률  ·  조건별 4,096경기  ·  막대는 95% 신뢰구간",
        ha="center",
        color=gray,
        fontsize=11,
    )
    save(fig, "opening_bias")


def broad_sweep():
    fig = figure(
        "세 상대 모두 평균 네 개 부근에서 승률이 높았다",
        "카드형 6,000회  ·  네 번째부터 시작할 확률을 바꾼 17가지 조건  ·  큰 원은 원래 정책",
        6.1,
    )
    a = axis(fig, 0.21, 0.75, (2.91, 5.03), (18, 81), [3, 3.5, 4, 4.5, 5], range(20, 81, 10))
    a.set_yticklabels(["20%", "30", "40", "50", "60", "70", "80"])
    a.axvline(4, color=gray, lw=1, ls="--")
    for i, (opp, name, color) in enumerate(
        [("regular", "기본형", teal), ("expert4", "Expert v4", ink), ("long", "같은 모델", rust)]
    ):
        fig.text(0.1 + 0.3 * i, 0.805, "●  " + name + " 상대", color=color, weight="bold")
        rows = read(f"bias/long_{opp}_20270327_8192.json")
        pts = sorted(
            (v["opened"], *v["win"])
            for k, v in rows.items()
            if k == "natural" or k.startswith("4_")
        )
        x, y, err = np.array(pts).T
        a.plot(x, y * 100, color=color, lw=2, marker="o", ms=3.5)
        a.fill_between(x, (y - err) * 100, (y + err) * 100, color=color, alpha=0.15, linewidth=0)
        point = rows["natural"]
        a.scatter(point["opened"], point["win"][0] * 100, s=94, color=color, ec="white", zorder=4)
    fig.text(
        0.5,
        0.105,
        "가로축은 라운드당 평균 원정 수  ·  세로축은 3라운드 경기 승률",
        ha="center",
        color=gray,
        fontsize=11,
    )
    fig.text(
        0.5,
        0.05,
        "각 점은 16,384경기의 평균  ·  음영은 승률의 95% 신뢰구간",
        ha="center",
        color=gray,
        fontsize=11,
    )
    save(fig, "opening_sweep")


if __name__ == "__main__":
    learning()
    sensitivity()
    broad_sweep()
