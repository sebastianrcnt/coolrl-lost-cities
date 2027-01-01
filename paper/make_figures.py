"""Generate publication-grade 3-panel overview figure for the Lost Cities paper."""
import csv
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "paper" / "fig1_overview.pdf"
OUT_PNG = ROOT / "paper" / "fig1_overview.png"


def load_gae_15():
    by_seed = {}
    for path in (
        ROOT / "docs/results/scratchpad/2026-12-29-gae-pairs/ppo1000.csv",
        ROOT / "docs/results/scratchpad/2026-12-29-gae-060/ppo1000.csv",
    ):
        with path.open() as f:
            for r in csv.DictReader(f):
                s = int(r["seed"])
                if 6 <= s <= 20:
                    by_seed.setdefault(s, {})[int(r["lam"])] = float(r["win"]) * 100.0
    return by_seed


def load_bonus_v1():
    pts = {}
    for p in sorted(
        glob.glob(str(ROOT / "docs/results/scratchpad/2026-12-31-one-sided-extra-seeds/s*-cells.csv"))
    ):
        with open(p) as f:
            for r in csv.DictReader(f):
                if r["update"] == "1000" and r["bank"] == "v1" and r["type"] == "bonus":
                    pts.setdefault(r["model"], []).append(
                        (float(r["on"]) * 100.0, float(r["pair"]) * 100.0)
                    )
    return pts


def main():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), dpi=300)

    # --- Panel A: 15 matched seeds across GAE lambda ---
    ax = axes[0]
    gae = load_gae_15()
    lams = [50, 60, 97]
    xs = [0, 1, 2]
    for s, d in sorted(gae.items()):
        ys = [d[lam] for lam in lams]
        ax.plot(xs, ys, color="#888888", alpha=0.35, lw=0.9, zorder=1)
        ax.scatter(xs, ys, color="#4C72B0", s=16, alpha=0.7, zorder=2)
    means = [np.mean([gae[s][lam] for s in gae]) for lam in lams]
    sds = [np.std([gae[s][lam] for s in gae], ddof=1) for lam in lams]
    ax.errorbar(
        xs,
        means,
        yerr=sds,
        fmt="o-",
        color="#C44E52",
        lw=1.8,
        ms=5,
        capsize=3,
        zorder=4,
        label="Mean ± SD (n=15)",
    )
    ax.axhline(50, color="#333333", ls="--", lw=0.8, alpha=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([r"$\lambda=0.50$", r"$\lambda=0.60$", r"$\lambda=0.97$"])
    ax.set_ylabel("Win Rate vs. Expert V4 (%)")
    ax.set_ylim(-5, 75)
    ax.set_title("(a) GAE $\\lambda$ Sensitivity (15 Matched Seeds)")
    ax.legend(loc="lower left", frameon=False)

    # --- Panel B: One-sided vs Paired on B10 (v1 test bank) ---
    ax = axes[1]
    y_min, y_max = -3, 58
    ax.axvspan(80, 103, ymin=0, ymax=(50 - y_min) / (y_max - y_min), color="#FADBD8", alpha=0.55, zorder=0)
    ax.text(
        91.5,
        45,
        "False-pass\nzone",
        ha="center",
        va="top",
        fontsize=7.2,
        color="#922B21",
        style="italic",
    )
    ax.axvline(80, color="#922B21", ls=":", lw=0.9)
    ax.axhline(50, color="#922B21", ls=":", lw=0.9)
    pts = load_bonus_v1()
    styles = [
        ("standard", "Std MLP (1k)", "#7F8C8D", "o"),
        ("card", "Card Head (1k)", "#2E86C1", "s"),
        ("mean", "Deep Sets C (1k)", "#28B463", "^"),
        ("others", "Deep Sets G (1k)", "#D4AC0D", "D"),
    ]
    for key, label, col, mk in styles:
        arr = np.array(pts[key])
        ax.scatter(arr[:, 0], arr[:, 1], color=col, marker=mk, s=24, alpha=0.85, label=label, zorder=3)
    # Add Color Attention 1k (s1-3) and Color Uniform 1k (s1-3) on exact same v1 test bank
    ax.scatter(
        [100.0, 100.0, 100.0],
        [9 / 160 * 100, 2 / 160 * 100, 0.0],
        color="#E67E22",
        marker="P",
        s=34,
        alpha=0.9,
        label="Color Attn (1k)",
        zorder=4,
    )
    ax.scatter(
        [100.0, 100.0, 156 / 160 * 100],
        [0.0, 0.0, 1 / 160 * 100],
        color="#1ABC9C",
        marker="X",
        s=34,
        alpha=0.9,
        label="Color Unif (1k)",
        zorder=4,
    )
    # Add Color Transformer 3k (s1, s3) on exact same v1 test bank
    ax.scatter(
        [159 / 160 * 100, 158 / 160 * 100],
        [1 / 160 * 100, 4 / 160 * 100],
        color="#8E44AD",
        marker="*",
        s=80,
        edgecolor="black",
        linewidth=0.4,
        label="Color Transf. (3k)",
        zorder=5,
    )
    ax.set_xlabel("One-Sided B10 Accuracy (%)")
    ax.set_ylabel("Paired B10 Accuracy (%)")
    ax.set_xlim(45, 103)
    ax.set_ylim(y_min, y_max)
    ax.set_title("(b) One-Sided Illusion (v1 Test Bank)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.88, ncol=1, fontsize=6.5)

    # --- Panel C: Diagnostic-to-Match Dissociation (F3000) ---
    ax = axes[2]
    # Points: (B10 paired %, full-match win rate vs F3000 %)
    base_x, base_y = 2 / 160 * 100, 50.1
    ax.scatter([base_x], [base_y], color="#2C3E50", s=55, zorder=5, label="F3000 Base (Top-1)")
    interventions = [
        (52 / 160 * 100, 48.9, "#28B463", "s", "+Length (run 1)", (-16, 8)),
        (4 / 160 * 100, 47.4, "#7DCEA0", "s", "+Length (repeat)", (-4, -14)),
        (145 / 160 * 100, 28.8, "#C0392B", "^", "+32 Rollouts", (-52, 5)),
        (145 / 160 * 100, 49.5, "#E67E22", "D", "+512 Rollouts", (-56, 7)),
    ]
    for x, y, col, mk, lbl, offset in interventions:
        ax.annotate(
            "",
            xy=(x, y),
            xytext=(base_x, base_y),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1, alpha=0.8, shrinkA=4, shrinkB=5),
            zorder=3,
        )
        ax.scatter([x], [y], color=col, marker=mk, s=42, zorder=4)
        ax.annotate(
            lbl,
            xy=(x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.2,
            color=col,
            fontweight="bold",
        )
    ax.axhline(50, color="#333333", ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel("Paired B10 Bonus Accuracy (%)")
    ax.set_ylabel("Full-Match Win Rate vs. F3000 (%)")
    ax.set_xlim(-5, 102)
    ax.set_ylim(22, 58)
    ax.set_title("(c) Diagnostic vs. Match Dissociation")

    plt.tight_layout(w_pad=1.6)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, bbox_inches="tight")
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
