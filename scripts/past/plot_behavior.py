# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Render figures from local experiment logs. Run from the project root with uv run."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path("runs/archive/2026-12-27-pre-docker/behavior")
OUT = Path("runs/tmp/pre-docker-figures")
OUT.mkdir(parents=True, exist_ok=True)
ink, teal, rust, gray = "#16353d", "#00796e", "#b44b25", "#50646a"
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next(
    (
        f
        for f in [
            "Sarasa Gothic K",
            "Noto Sans CJK KR",
            "Noto Sans CJK JP",
            "Malgun Gothic",
            "Apple SD Gothic Neo",
        ]
        if f in fonts
    ),
    None,
)
if font is None:
    raise SystemExit("A Korean font is required, e.g. Noto Sans CJK.")
plt.rcParams.update(
    {
        "font.family": font,
        "font.size": 13,
        "text.color": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.unicode_minus": False,
        "lines.solid_capstyle": "round",
    }
)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def figure(title, sub, height=5):
    fig = plt.figure(figsize=(8, height), facecolor="#ffffff")
    fig.text(0.05, 1 - 0.33 / height, title, fontsize=18, weight="bold")
    fig.text(0.05, 1 - 0.65 / height, sub, color=gray, fontsize=12)
    return fig


def axis(fig, bottom, top, xlim, ylim, xt, yt):
    ax = fig.add_axes([0.11, bottom, 0.83, top - bottom])
    ax.set(xticks=xt, yticks=yt, xlim=xlim, ylim=ylim)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", color="#dce5e4", lw=0.8)
    ax.set_axisbelow(True)
    return ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180)
    plt.close(fig)


def label(ax, x, y, s, color=teal, dx=0, dy=10, ha="center"):
    ax.annotate(
        s,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        ha=ha,
        weight="bold",
        fontsize=13,
    )


def early(root):
    fig = figure(
        "1순위만 고르면 초반에 400턴 제한에 자주 걸렸다",
        "기본 모델  ·  시점당 1,536라운드  ·  덱이 남은 채 400턴에 끝난 비율 (%)",
        6.8,
    )
    for idx, (lo, hi, top, bot, yticks) in enumerate(
        [(0, 10, 0.78, 0.53, [0, 40, 80]), (10, 50, 0.345, 0.11, [0, 0.4, 0.8])]
    ):
        ax = axis(
            fig,
            bot,
            top,
            (lo, hi),
            (-0.08 * yticks[-1], yticks[-1] * 1.14),
            [0, 1, 2, 5, 10] if idx == 0 else [10, 20, 30, 40, 50],
            yticks,
        )
        for mode, c in [("greedy", rust), ("sampled", teal)]:
            pts = [
                (int(d["checkpoint"][-4:]), 100 * d["forced_rounds"] / d["rounds_completed"])
                for d in read(root / f"{mode}.jsonl")
                if Path(d["checkpoint"]).name.startswith("update")
                and lo <= int(d["checkpoint"][-4:]) <= hi
            ]
            x, y = zip(*pts)
            ax.plot(
                x,
                y,
                color=c,
                marker="o",
                lw=2.6,
                ms=6,
                clip_on=False,
                linestyle="--" if mode == "sampled" else "-",
            )
            if mode == "greedy":
                label(ax, x[0], y[0], f"{y[0]:.2f}%", c, dx=9, dy=-1, ha="left")
                label(ax, x[-1], y[-1], f"{y[-1]:.2f}%", c, ha="right")
    fig.text(0.05, 0.83, "첫 10회", weight="bold")
    fig.text(0.43, 0.83, "● 1순위만 선택", color=rust, weight="bold")
    fig.text(0.70, 0.83, "– – 확률대로 선택", color=teal, weight="bold")
    fig.text(0.05, 0.39, "10~50회 확대  ·  세로축 최대 눈금 0.8%", weight="bold")
    fig.text(0.5, 0.014, "누적 학습 횟수", ha="center", color=gray)
    save(fig, "stall")


def curve():
    data = json.loads(Path("runs/archive/2026-12-27-pre-docker/curve/evaluation.json").read_text())["results"]
    x = [50, 500, 1000, 1250, 1500, 1750, 2000]
    y, lo, hi = np.array([data[f"{i}_vs_web"]["win"] for i in x]).T * 100
    fig = figure(
        "웹 모델 상대 승률은 학습 1,750회에 50%를 넘었다",
        "시점마다 8,192경기  ·  막대는 카드 배치별 95% 신뢰구간  ·  승률 (%)",
    )
    ax = axis(
        fig, 0.18, 0.79, (0, 2050), (-1, 59), [0, 500, 1000, 1500, 2000], [0, 10, 20, 30, 40, 50]
    )
    ax.axhline(50, ls="--", color=gray, lw=1.1)
    ax.errorbar(x, y, yerr=[y - lo, hi - y], color=teal, lw=2.5, marker="o", capsize=4)
    for i in [0, 1, 2, 5, 6]:
        label(
            ax,
            x[i],
            y[i],
            f"{y[i]:.1f}%",
            dy=-23 if i in (2, 6) else 12,
            ha="right" if i == 6 else "left" if i == 0 else "center",
        )
    fig.text(0.5, 0.035, "누적 학습 횟수", ha="center", color=gray)
    save(fig, "scaling")


def profit(run):
    rows = read(run / "metrics.jsonl")
    assert len(rows) == 1000
    bins = [rows[i : i + 10] for i in range(0, len(rows), 10)]

    def total(key):
        return np.array([sum(r[key] for r in b) for b in bins])

    x = np.arange(10, 1001, 10)
    five = np.array([sum(r["opened_histogram"][5] for r in b) for b in bins])
    rate = 50 * five / total("rounds_completed")
    loss = 100 * total("all_open_losing_boards") / five
    pts = total("expedition_points") / total("opened_expeditions")
    fig = figure(
        "다섯 색 모두 시작하면서도 적자를 줄였다",
        "학습 중 자가대국  ·  10회씩 묶어 집계  ·  양쪽 플레이어 모두 포함",
        6.8,
    )
    ticks = [0, 200, 400, 600, 800, 1000]
    a = axis(fig, 0.55, 0.8, (0, 1000), (0, 112), ticks, [0, 50, 100])
    for y, c in [(rate, teal), (loss, rust)]:
        a.plot(x, y, color=c, lw=2.5)
    fig.text(0.05, 0.84, "다섯 색 모두 시작한 비율 (%)", color=teal, weight="bold")
    fig.text(0.49, 0.84, "그중 총점이 음수인 비율 (%)", color=rust, weight="bold")
    label(a, 30, loss[0], f"{loss[0]:.1f}%", rust, dx=14, dy=-15, ha="left")
    label(a, 1000, loss[-1], f"{loss[-1]:.1f}%", rust, ha="right")
    label(a, 1000, rate[-1], f"{rate[-1]:.1f}%", teal, dy=-18, ha="right")
    b = axis(fig, 0.11, 0.37, (0, 1000), (-6, 5), ticks, [-6, -3, 0, 3])
    b.axhline(0, color=gray, ls="--")
    b.plot(x, pts, lw=2.5, color=teal)
    label(b, 10, pts[0], f"{pts[0]:+.2f}점", dx=16, dy=-1, ha="left")
    label(b, 1000, pts[-1], f"{pts[-1]:+.2f}점", dy=-22, ha="right")
    fig.text(0.05, 0.41, "원정 하나당 평균 점수", weight="bold")
    fig.text(0.5, 0.018, "누적 학습 횟수", ha="center", color=gray)
    save(fig, "profit")


def sweep(path):
    rows = sorted(read(path), key=lambda row: (row["entropy"], row["seed"]))
    if len(rows) != 4:
        raise ValueError("Expected two settings and two seeds per setting")
    fig = figure(
        "탐색을 유도하는 강도에 따른 맞대결 결과",
        "기본값 0.01과 비교  ·  학습 150회  ·  가로선은 95% 신뢰구간",
        4.8,
    )
    span = max(abs(d["lead"]) + d["halfwidth"] for d in rows)
    step = max(1, int(np.ceil(span / 2)))
    ax = fig.add_axes([0.26, 0.21, 0.66, 0.57])
    ax.set(
        xlim=(-2.6 * step, 2.6 * step),
        ylim=(-0.65, 3.85),
        xticks=np.arange(-2, 3) * step,
        yticks=[3, 2, 1, 0],
        yticklabels=[
            f"계수 {d['entropy']:g}  ·  {'가' if d['seed'] == 20260716 else '나'}" for d in rows
        ],
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis="x", color="#e0e9e8")
    ax.axvline(0, color=gray, ls="--")
    ax.axhline(1.5, color="#e0e9e8")
    for i, row in enumerate(rows):
        x = row["lead"]
        c = teal if i < 2 else rust
        ax.errorbar(x, 3 - i, xerr=row["halfwidth"], fmt="o", color=c, capsize=5, lw=2.6)
        label(ax, x, 3 - i, f"{x:+.2f}", c, dy=9)
    fig.text(
        0.57,
        0.04,
        "평균 점수 차이 (점)  ·  오른쪽일수록 기본 모델보다 유리",
        ha="center",
        color=gray,
        fontsize=12,
    )
    save(fig, "sweep")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="1,000-update training directory")
    parser.add_argument("--eval-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.run is None:
        (args.run,) = ROOT.glob("*_behavior")
    profit(args.run)
    if (args.eval_dir / "greedy.jsonl").is_file():  # Historical two-mode comparison only.
        early(args.eval_dir)
    if Path("runs/archive/2026-12-27-pre-docker/curve/evaluation.json").is_file():
        curve()
    if (args.eval_dir / "paired.jsonl").is_file():
        sweep(args.eval_dir / "paired.jsonl")
