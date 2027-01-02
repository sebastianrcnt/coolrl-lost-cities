"""LCSS v2.2: last-card questions whose answers hold against any rival and any hidden card.

    python -m scripts.lcss22 build
    python -m scripts.lcss22 check
    python -m scripts.lcss22 score NAME=CHECKPOINT v4 v5 --output picks.json
    python -m scripts.lcss22 report picks.json
    python -m scripts.lcss22 exam

One card is left and every option draws it, so the round ends at once and only the points of
the card count. Plan: docs/plans/lcss-v2.2.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import lcss as L
from scripts import lcss3
from scripts.lcss import gain, points, rank

BANK = Path(__file__).resolve().parents[1] / "configs" / "lcss-v2.2" / "test.json"
KINDS = {"bonus": "score", "wager": "score", "late_open": "opening"}
SEED, PAIRS, LEAD = 92202, 60, 2
EXAM = BANK.parents[2] / "web" / "src" / "exam" / "questions.json"
EXAM_SEED, EXAM_PAIRS = 7, 8  # Pairs of each form on the web page.


def settled(item):
    """The answer ends the round and no legal move that ends it scores more."""
    pos = L.rebuild(item)
    value = [gain(pos, o["card"], o["play"]) for o in item["options"]]
    best = value[item["answer"]]
    rest = [v for k, v in enumerate(value) if k != item["answer"]]
    return (
        pos.deck == 1
        and all(o["draw"] == 0 for o in item["options"])
        and best - max(rest) >= LEAD
        and best == max(gain(pos, *m[:2]) for m in L.legal_moves(pos))
    )


def pairs(items):
    out = {}
    for item in items:
        out.setdefault(item["set"], []).append(item)
    return list(out.values())


def build():
    """The settled pairs of v2.1, then new ones of the same forms up to PAIRS of each."""
    old = json.loads((lcss3.BANKS / "test.json").read_text())["items"]
    human = json.loads((lcss3.BANKS / "human.json").read_text())["items"]
    known = {L.rebuild(i).key() for i in old + human}
    rng = np.random.default_rng(SEED)
    found = []
    for kind, area in KINDS.items():
        kept = [
            [dict(i, source="v2.1") for i in p]
            for p in pairs([i for i in old if i["type"] == kind])
            if all(map(settled, p))
        ]
        while len(kept) < PAIRS:
            bases = []
            while len(bases) < 3000:
                deck = int(rng.integers(1, 6))
                p = lcss3.compose(rng, deck, {}, busy=0.9, filler=lambda p, c: True)
                if p:
                    bases.append(p)
            made, _, _ = L.generate(
                kind, bases, rng, 0, 3000, 10**9, None, False, known, lambda *a, **k: None
            )
            for _, _, views in made:
                pair = []
                for view, (pos, menu, answer, *_) in enumerate(views):
                    order = rng.permutation(4).tolist()
                    options = [
                        dict(
                            card=menu[k][0],
                            play=menu[k][1],
                            draw=menu[k][2],
                            action=L.action(pos, menu[k]),
                            text=lcss3.describe(pos, menu[k]),
                        )
                        for k in order
                    ]
                    item = dict(view=view, area=area, type=kind, grade="P", deck_left=pos.deck)
                    item |= L.history(pos, int(rng.integers(1 << 30)))
                    pair.append(
                        dict(
                            item,
                            options=options,
                            answer=order.index(answer),
                            reason="last",
                            source="new",
                        )
                    )
                if len(kept) < PAIRS and all(map(settled, pair)):
                    kept.append(pair)
            print(kind, len(kept), flush=True)
        found += kept
    items = []
    for number, pair in enumerate(found):
        items += [dict(i, set=number) for i in pair]
    items = [items[i] for i in rng.permutation(len(items))]
    for i, item in enumerate(items):
        item["id"] = f"v2.2-{i + 1:04d}"
    bank = dict(version="lcss-v2.2", split="test", sha256=L.digest(items), items=items)
    BANK.parent.mkdir(parents=True, exist_ok=True)
    BANK.write_text(json.dumps(bank, ensure_ascii=False) + "\n")
    print(len(items), "items", bank["sha256"])


def load():
    bank = json.loads(BANK.read_text())
    if L.digest(bank["items"]) != bank["sha256"]:
        raise ValueError("The bank does not match its hash")
    return bank


def hits(items, picks):
    """Player by pair. A pair counts only if both views are right."""
    sets = {}
    for i, item in enumerate(items):
        sets.setdefault(item["set"], []).append(i)
    right = np.atleast_2d(picks) == np.array([i["answer"] for i in items])
    return right[:, list(sets.values())].all(2)


def columns(items):
    first = {i["set"]: i for i in items}
    kind = np.array([i["type"] for i in first.values()])
    source = np.array([i["source"] for i in first.values()])
    return {
        "전체": kind != "",
        **{k: kind == k for k in KINDS},
        "v2.1에서 온 쌍": source == "v2.1",
        "새 쌍": source == "new",
    }


def partial(pos, card, play, bonus=True, wagers=True):
    """Points of a card for a player that forgets a rule."""
    if not play:
        return 0

    def total(cards):
        if not cards:
            return 0
        value = points(cards) if bonus else points(cards) - 20 * (len(cards) >= 8)
        if wagers:
            return value
        return sum(map(rank, cards)) - 20 + 20 * (bonus and len(cards) >= 8)

    own = pos.cards(L.M, card // 12)
    return total([*own, card]) - total(own)


def shortcuts(items):
    """Picks of players that follow one simple habit."""
    spots = [L.rebuild(i) for i in items]

    def by(score):
        return [
            max(range(4), key=lambda k: score(p, i["options"][k])) for i, p in zip(items, spots)
        ]

    return {
        "늘 높은 카드 내기": by(lambda p, o: (o["play"], rank(o["card"]))),
        "늘 낮은 카드 내기": by(lambda p, o: (o["play"], -rank(o["card"]))),
        "늘 버리기": by(lambda p, o: (not o["play"], -rank(o["card"]))),
        "보너스를 빼고 계산": by(lambda p, o: partial(p, o["card"], o["play"], bonus=False)),
        "투자를 빼고 계산": by(lambda p, o: partial(p, o["card"], o["play"], wagers=False)),
        "점수 계산": by(lambda p, o: gain(p, o["card"], o["play"])),
    }


def table(rows, items):
    parts = columns(items)
    lines = ["| 플레이어 | 수 | " + " | ".join(f"{k} ({v.sum()})" for k, v in parts.items()) + " |"]
    lines.append("|---|---:" + "|---:" * len(parts) + "|")
    for name, picks in rows.items():
        h = hits(items, np.array(picks))
        cells = [f"{100 * h[:, v].mean():.1f}" for v in parts.values()]
        lines.append(f"| {name} | {len(h)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def score(models, output):
    """The option with the highest probability, for each model."""
    bank = load()
    items = bank["items"]
    spots = [L.rebuild(i) for i in items]
    states = L.stack(spots)
    menus = np.zeros((len(items), 4, 96), bool)
    for i, (item, pos) in enumerate(zip(items, spots)):
        for k, o in enumerate(item["options"]):
            menus[i, k, L.equivalents(pos, o)] = True
    out = {}
    for model in models:
        name, _, path = model.partition("=")
        if name in ("v4", "v5"):
            moves = (
                L.v4_choice(states, menus.any(1)) if name == "v4" else L.v5_choice(states, menus)
            )[0]
            picks = menus[np.arange(len(items)), :, moves].argmax(1)
        else:
            picks = (L.model_probs(path, states)[:, None] * menus).sum(-1).argmax(1)
        out[name] = picks.tolist()
        print(name, f"{100 * hits(items, picks).mean():.1f}", flush=True)
    output.write_text(json.dumps(dict(sha256=bank["sha256"], picks=out)) + "\n")


def report(path):
    bank, got = load(), json.loads(path.read_text())
    if bank["sha256"] != got["sha256"]:
        raise ValueError("The picks belong to another bank")
    groups = {}
    for name, picks in got["picks"].items():
        groups.setdefault(name.rpartition("-")[0] or name, []).append(picks)
    print(table(groups, bank["items"]))


def exam():
    """Questions of the web page: a fixed sample of the test, the twins at least six apart."""
    bank = load()
    rng = np.random.default_rng(EXAM_SEED)
    chosen = []
    for kind in KINDS:
        group = pairs([i for i in bank["items"] if i["type"] == kind])
        chosen += [group[k] for k in rng.choice(len(group), EXAM_PAIRS, replace=False)]
    questions = []
    for item in (i for pair in chosen for i in pair):
        pos = L.rebuild(item)
        plays = [o["card"] for o in item["options"] if o["play"]]
        note = [L.points_text(pos, card, True) for card in plays]
        if len(plays) < len(item["options"]):
            note.append("버리면 0점입니다.")
        keys = ("id", "set", "type", "deck", "first", "actions", "deck_left", "answer")
        options = [{k: o[k] for k in ("card", "play", "draw", "text")} for o in item["options"]]
        questions.append(dict({k: item[k] for k in keys}, options=options, note=" ".join(note)))
    while True:
        questions = [questions[k] for k in rng.permutation(len(questions))]
        at = {}
        for k, q in enumerate(questions):
            at.setdefault(q["set"], []).append(k)
        if min(b - a for a, b in at.values()) >= 6:
            break
    data = dict(
        version=bank["version"],
        bank=bank["sha256"],
        sha256=L.digest(questions),
        questions=questions,
    )
    EXAM.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(EXAM, len(questions))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("build", "check", "score", "report", "exam"))
    parser.add_argument("rest", nargs="*", help="NAME=CHECKPOINT, v4, v5 or the picks to report")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build()
    elif args.command == "check":
        items = load()["items"]
        if not all(map(settled, items)):
            raise SystemExit("An answer is not settled")
        print(table(shortcuts(items), items))
    elif args.command == "exam":
        exam()
    elif args.command == "score":
        score(args.rest, args.output)
    else:
        report(Path(args.rest[0]))


if __name__ == "__main__":
    main()
