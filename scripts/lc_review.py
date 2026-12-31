"""Export a web game's full line and a focal decision for local case review."""

import argparse
import json
import re
from pathlib import Path

COLORS = ("빨강", "파랑", "초록", "노랑", "보라")


def card(i):
    if type(i) is not int or not 0 <= i < 60:
        raise ValueError("invalid card")
    return COLORS[i // 12] + ("투자" if i % 12 < 3 else str(i % 12 - 1))


def names(ids):
    return " ".join(map(card, ids)) or "없음"


def games(root):
    latest = {}
    for path in root.glob("*/*/*.json"):
        game = path.parent.name
        if re.fullmatch("[0-9a-f]{32}", game) and re.fullmatch(
            r"\d{4}-[0-9a-f]{32}\.json", path.name
        ):
            latest[path.parent] = max(latest.get(path.parent, 0), path.stat().st_mtime_ns)
    return sorted(latest, key=latest.get, reverse=True)


def line(folder):
    records = [json.loads(p.read_text()) for p in folder.glob("????-*.json")]
    # Upload retries can arrive out of order. Keep just the selected branch.
    records.sort(key=lambda r: (r["time"], len(r["actions"])))
    if any(r["game"] != folder.name for r in records):
        raise ValueError("inconsistent game ID")
    index = {tuple(r["actions"]): r for r in records}
    actions = tuple(records[-1]["actions"])
    if any(actions[:i] not in index for i in range(1, len(actions) + 1)):
        # Continuing after an undo starts a new game ID, so earlier moves stay
        # with the original game. The same deal and actions give the same state.
        seed, mode = records[-1]["seed"], records[-1]["mode"]
        for p in sorted(folder.parent.glob("*/????-*.json")):
            if p.parent == folder or int(p.name[:4]) >= len(actions):
                continue
            r = json.loads(p.read_text())
            key = tuple(r["actions"])
            if (r["seed"], r["mode"], r["game"]) == (seed, mode, p.parent.name):
                if key == actions[: len(key)]:
                    index.setdefault(key, r)
    path = []
    for i in range(1, len(actions) + 1):
        row = index.get(actions[:i])
        if not row or row["action"] != actions[i - 1]:
            raise ValueError(f"Missing or inconsistent move {i}")
        if not re.fullmatch("[0-9a-f]{32}", row["id"]):
            raise ValueError("invalid move id")
        path.append(row)
    return path


def describe(rows, ply):
    if ply is None:
        ply = next((i for i in range(len(rows), 0, -1) if rows[i - 1]["player"] == 0), len(rows))
    if not 1 <= ply <= len(rows):
        raise ValueError(f"Expected move 1..{len(rows)}")
    focus, end = rows[ply - 1], rows[-1]
    state = focus["before"]["round"]
    result = "최종" if end["done"] else "진행 중"
    text = [
        f"# {end['game']} · {ply}수 검토",
        f"{result} · 마지막 기록 {len(rows)}수 · 누적 점수 {end['score']} (나, 상대)",
        f"## {focus['round']}라운드 {focus['turn']}번째 행동 직전",
        f"이전 라운드 누적 {focus['before']['carry']}",
    ]
    for code, label in enumerate(("내 손", "상대 손", "내 원정", "상대 원정"), 1):
        text.append(label + " · " + names(i for i, v in enumerate(state["cardLoc"]) if v == code))
    for color, pile in zip(COLORS, state["piles"], strict=True):
        if pile:
            text.append(color + " 버림 (맨 위부터) · " + names(reversed(pile)))
    text.append("남은 덱 (다음 장부터) · " + names(state["deckOrder"][state["drawPtr"] :]))
    text.append("## 전체 기보 · 수 / 라운드 / 주체 / 행동 / 인출 / 누적 점수")
    for i, r in enumerate(rows, 1):
        who = ("나", "상대")[r["player"]]
        place = ("원정", "버림")[r["placeType"]]
        src = ("덱", *COLORS)[r["drawSource"]]
        mark = "★" if i == ply else ""
        text.append(
            f"{mark}{i} / {r['round']} / {who} / {card(r['card'])} {place} / {src}에서 {card(r['drawn'])} / {r['score']}"
        )
    return ply, "\n\n".join(text) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", default="")
    p.add_argument("--ply", type=int)
    p.add_argument("--list", action="store_true")
    p.add_argument("--pin", action="store_true")
    p.add_argument("--unpin", action="store_true")
    args = p.parse_args()
    out = Path("runs/advisor")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    pin = out / "game"
    if args.unpin:
        pin.unlink(missing_ok=True)
        return
    folders = games(Path("runs/records"))
    if args.list:
        for f in folders[:12]:
            print(f.name, f.parent.name)
        return
    prefix = args.game or (pin.read_text().strip() if pin.exists() else "")
    matches = [f for f in folders if f.name.startswith(prefix)] if prefix else folders[:1]
    if len(matches) != 1:
        p.error("No unique match. Use --list and --game ID.")
    folder = matches[0]
    rows = line(folder)
    ply, text = describe(rows, args.ply)
    if args.pin:
        pin.write_text(folder.name)
    target = out / "cases" / folder.name / f"{ply:04d}-{rows[ply - 1]['id']}"
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    (target / "review.md").write_text(text)
    print(target / "review.md")
    print(folder)


if __name__ == "__main__":
    main()
