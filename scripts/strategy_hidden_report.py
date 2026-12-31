"""Tables from a frozen hidden-card bank that do not involve any policy."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.strategy_hidden import GRADES, TILTS
from scripts.strategy_hidden_exact import best1, parse, play, rank_of, solve


def name(card):
    r = rank_of(card)
    return "ABCDE"[card // 12] + (str(r) if r else "w" + str(card % 12 + 1))


def names(cards):
    return " ".join(map(name, sorted(cards))) or "없음"


def action_name(hand, action):
    slot, move = divmod(int(action), 12)
    place = "버리기" if move >= 6 else "내기"
    source = "덱" if move % 6 == 0 else "ABCDE"[move % 6 - 1] + " 더미"
    return f"{name(hand[slot])} {place}, {source}"


def groups(values, theirs):
    """Hands that differ only in cards they cannot score with share a row."""
    out = defaultdict(list)
    for i, h in enumerate(values.hands):
        out[tuple(x for x in h if (play(theirs, x) or (0,))[0] > 0)].append(i)
    return sorted(out.items(), key=lambda kv: (-len(kv[0]), kv[0]))


def explain(loc, good, action=None):
    """Everything needed to check one view with pencil and paper."""
    hand, mine, theirs, piles, known, unseen = parse(loc)
    cards = [np.flatnonzero(loc == k) for k in range(7)]
    v = solve(loc)
    stock = v.actions % 6 == 0
    lines = [
        f"- 내 손패: {names(hand)}",
        f"- 내 원정: {names(cards[1])}",
        f"- 상대 원정: {names(cards[2])}",
        f"- 더미 맨 위: {names(cards[3])}",
        f"- 더미 아래: {names(cards[4])}",
        f"- 공개된 상대 손패: {names(known)}",
        f"- 미관측 10장: {names(unseen)}",
        f"- 그중 상대가 득점할 수 있는 카드: "
        f"{names(x for x in unseen if (play(theirs, x) or (0,))[0] > 0)}",
        "- 정답: " + "; ".join(action_name(hand, a) for a in np.flatnonzero(good)),
        "",
    ]
    stop = int(np.flatnonzero(stock)[v.low[stock].mean(1).argmax()])
    piled = np.flatnonzero(~stock)
    best = piled[v.low[piled].mean(1).argmax()]
    rival = piled[v.high[piled].mean(1).argmax()]
    if action is not None:
        best = rival = int(np.flatnonzero(v.actions == action)[0])
    shown = list(dict.fromkeys([stop, int(best), int(rival)]))
    lines += [
        "| 상대가 쥔 득점 카드 | 배치 수 | B | "
        + " | ".join(action_name(hand, v.actions[a]) for a in shown)
        + " |",
        "|---|---:|---:|" + "---:|" * len(shown),
    ]

    def cell(a, rows):
        lo, hi = v.low[a, rows], v.high[a, rows]
        if (lo == lo[0]).all() and (hi == hi[0]).all():
            return f"{lo[0]:g}" if lo[0] == hi[0] else f"{lo[0]:g} ~ {hi[0]:g}"
        return f"평균 {lo.mean():.2f} ~ {hi.mean():.2f}"

    for held, rows in groups(v, theirs):
        b = best1(theirs, v.hands[rows[0]])
        cells = " | ".join(cell(a, rows) for a in shown)
        lines.append(f"| {names(held)} | {len(rows)} | {b} | {cells} |")
    everyone = list(range(len(v.hands)))
    means = " | ".join(
        f"{v.low[a, everyone].mean():.3f} ~ {v.high[a, everyone].mean():.3f}" for a in shown
    )
    lines.append(f"| 균등 평균 | {len(v.hands)} | | {means} |")
    lines += ["", "| 행동 | L 평균 | U 평균 | L 최소 | U 최대 |", "|---|---:|---:|---:|---:|"]
    for i in np.argsort(-v.high.mean(1), kind="stable"):
        lines.append(
            f"| {action_name(hand, v.actions[i])} | {v.low[i].mean():.3f} | "
            f"{v.high[i].mean():.3f} | {v.low[i].min():g} | {v.high[i].max():g} |"
        )
    return "\n".join(lines)


def win_check(loc, margin, good):
    """(answers provably no worse in worst-case win rate, strictly better, contradicted)."""
    v = solve(loc)
    ok = good[v.actions]
    low = (margin + v.low > 0).mean(1)
    high = (margin + v.high > 0).mean(1)
    if ok.all():
        return True, False, False
    inside, outside = low[ok].max(), high[~ok].max()
    return (
        bool(inside >= outside),
        bool(inside > outside),
        bool(low[~ok].max() > high[ok].max()),
    )


def load(folder):
    from scripts.strategy_bench import read

    manifest = json.loads((folder / "manifest.json").read_text())
    return read(folder / "key.npz", manifest["key"]), read(
        folder / "positions.npz", manifest["positions"]
    )


def summarize(folder):
    key, rows = load(folder)
    n = len(key["grade"])
    loc = rows["loc"].reshape(n, 2, 60)
    margin = (rows["margin"] + rows["carry"]).reshape(n, 2)
    wins = np.array(
        [[win_check(loc[i, s], margin[i, s], key["good"][i, s]) for s in (0, 1)] for i in range(n)]
    )
    out = []
    for g in GRADES:
        for slot in ("switch", "stay_stop", "stay_extend"):
            idx = (key["grade"] == g) & (key["slot"] == slot)
            gap, robust = key["gap"][idx], key["robust"][idx]
            record = dict(
                grade=g,
                kind=slot,
                pairs=int(idx.sum()),
                pairs_with_split_hands=int(key["mixed"][idx].any(1).sum()),
                views_with_split_hands=int(key["mixed"][idx].sum()),
                gap_min=gap.min(),
                gap_median=np.median(gap),
                gap_max=gap.max(),
                blind_loss_mean=key["blind_loss"][idx].mean(),
                playable_change=np.abs(np.diff(key["useful"][idx], axis=1)).mean(),
                win_not_worse_views=int(wins[idx][..., 0].sum()),
                win_strict_views=int(wins[idx][..., 1].sum()),
                win_contradicted_views=int(wins[idx][..., 2].sum()),
            )
            for t in (0.125, 0.25, 0.5, 2, 4, 8):
                record[f"robust_x{t:g}"] = int(robust[:, np.isclose(TILTS, t)].sum())
            out.append(record)
    with (folder / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, out[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(
            {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in out
        )
    names_ = [f"{g}/{s}" for g, s in zip(key["grade"], key["slot"], strict=True)]
    with (folder / "items.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "pair set color_mine color_theirs side kind gap blind_loss split_hands "
            "stop_hand_share extend_hand_share playable_held".split()
        )
        for i in range(n):
            for s in (0, 1):
                w.writerow(
                    [i, names_[i], *key["colors"][i], s, key["kinds"][i, s]]
                    + [round(float(key["gap"][i, s]), 4), round(float(key["blind_loss"][i]), 4)]
                    + [int(key["mixed"][i, s]), *key["shares"][i, s].round(4)]
                    + [round(float(key["useful"][i, s]), 4)]
                )
    print((folder / "summary.csv").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pair", type=int, help="print one pair instead")
    args = parser.parse_args()
    if args.pair is None:
        summarize(args.folder)
        return
    key, rows = load(args.folder)
    for s in (0, 1):
        i = 2 * args.pair + s
        print(f"\n### {'가나'[s]} · {key['grade'][args.pair]} · {key['kinds'][args.pair, s]}\n")
        print(explain(rows["loc"][i], key["good"][args.pair, s]))


if __name__ == "__main__":
    main()
