"""Draw positions on the web game's board and save a picture.

    uv run python -m scripts.show_position puzzle bonus 0
    uv run python -m scripts.show_position puzzle multiplier 3 --models color-s1 g3000
    uv run python -m scripts.show_position game record.json 12

A puzzle is a unit of the strategy benchmark's test set. Pairs are drawn side by side. A game is
a record with the keys seed, mode and actions, shown before the given move (0 is the first).
Models are names of predictions made by scripts.strategy_bench. Needs web/node_modules and
Chromium, from ``npx playwright install chromium-headless-shell``.
"""

import argparse
import base64
import itertools
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

PAIRS = {
    "bonus": "8장 보너스 (+20점)",
    "bonus20": "8장 보너스 대 20점",
    "bonus27": "8장 보너스 대 27점",
    "multiplier": "투자 카드의 배수",
    "open": "새 원정을 여는 비용 (−20점)",
}
SINGLE = {"rank": "같은 색 큰 숫자", "repeat_wager": "추가 투자"}


def test_cases():
    """Colors of the target and the other card, then the case, in the order of the test set."""
    from scripts.strategy_bench import SPLITS
    from scripts.strategy_fixtures import _deal

    _, _, seed, variants = SPLITS["test"]
    rng = np.random.default_rng(seed)
    # The order of strategy_fixtures.bank with bonus controls.
    names = ("multiplier", "bonus", "open", "rank", "repeat_wager", "bonus20", "bonus27")
    return [
        (a, b, *case)
        for name in names
        for a, b in itertools.permutations(range(5), 2)
        for _ in range(variants)
        for case in _deal(name, a, b, rng)
    ]


def forced_choices(models, root, size):
    """Move probabilities with deck draws only, as in the pair score."""
    if not models:
        return {}
    manifest = json.loads((root / "manifest.json").read_text())
    with np.load(root / "cases.npz") as data:
        rows = data["inverse"][manifest["natural"] + size :][:size]
    prob = {}
    for name in models:
        with np.load(root / f"pred-{name}.npz") as data:
            prob[name] = data["prob"][rows]
    return prob


def own_moves(deck, actions):
    """The mover's earlier cards of the round and whether each was played."""
    stream = [*deck[8:16], *deck[17:58:2]]
    return [(int(card), a % 12 < 6) for card, a in zip(stream, actions[1::2], strict=False)]


def puzzle(kind, number, models, root):
    cases = test_cases()
    prob = forced_choices(models, root, len(cases))
    sides = [f"{kind}_off", f"{kind}_on"] if kind in PAIRS else [kind]
    prob = {}
    if models:
        manifest = json.loads((root / "manifest.json").read_text())
        with np.load(root / "cases.npz") as data:
            inverse = data["inverse"]
        # The second copy of the puzzles allows deck draws only, as in the pair score.
        rows = inverse[manifest["natural"] + len(cases) :][: len(cases)]
        for name in models:
            with np.load(root / f"pred-{name}.npz") as data:
                prob[name] = data["prob"][rows]
    views = []
    for side in sides:
        rows = [i for i, case in enumerate(cases) if case[2] == side]
        if not 0 <= number < len(rows):
            raise SystemExit(f"{kind} has units 0 to {len(rows) - 1}")
        target, _, _, deck, actions, _ = cases[rows[number]]
        placed = sum(card // 12 == target and played for card, played in own_moves(deck, actions))
        color = ("빨강", "파랑", "초록", "노랑", "보라")[target]
        views.append(
            dict(
                title=f"{color} {placed}장이 놓인 상황",
                orders=[list(range(60)), list(range(60)), [int(x) for x in deck]],
                coins=[0, 0, 0],
                rounds=3,
                actions=[6] * 88 + [int(a) for a in actions],
                models={name: p[rows[number]].tolist() for name, p in prob.items()},
            )
        )
    return dict(title=f"{(PAIRS | SINGLE)[kind]} · {number}번", views=views)


def game(path, ply):
    record = json.loads(path.read_text())
    if not 0 <= ply <= len(record["actions"]):
        raise SystemExit(f"The record has {len(record['actions'])} moves")
    view = dict(title=f"{ply}번째 수 직후", seed=record["seed"], rounds=record["mode"])
    return dict(
        title=f"대국 {record['seed']}", views=[view | dict(actions=record["actions"][:ply])]
    )


def browser():
    if path := os.environ.get("CHROMIUM"):
        return path
    found = Path.home().glob(".cache/ms-playwright/chromium_headless_shell-*/*/*headless*shell")
    if not (paths := sorted(found)):
        raise SystemExit("Run: npx playwright install chromium-headless-shell")
    return str(paths[-1])


def capture(data, output, port):
    hash_ = base64.b64encode(json.dumps(data).encode()).decode()
    url = f"http://127.0.0.1:{port}/position.html"
    vite = ["npx", "vite", "--host", "127.0.0.1", "--port", str(port), "--strictPort"]
    server = subprocess.Popen(
        vite,
        cwd="web",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        for _ in range(100):
            if server.poll() is not None:
                raise SystemExit(f"Vite stopped. Is port {port} in use?")
            try:
                urllib.request.urlopen(url, timeout=1).close()
                break
            except OSError:
                time.sleep(0.1)
        width = max(1024, 56 + 788 * len(data["views"]) - 28)
        height = 1080 + 34 * max(len(v.get("models", ())) for v in data["views"])
        flags = [
            f"--window-size={width},{height}",
            "--hide-scrollbars",
            "--virtual-time-budget=8000",
        ]
        command = [browser(), "--disable-gpu", *flags, f"--screenshot={output.resolve()}"]
        subprocess.run([*command, f"{url}#{hash_}"], check=True, capture_output=True, timeout=60)
    finally:
        os.killpg(server.pid, 15)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("puzzle")
    one.add_argument("kind", choices=[*PAIRS, *SINGLE])
    one.add_argument("number", type=int)
    one.add_argument("--models", nargs="*", default=[])
    one.add_argument("--root", type=Path, default=Path("runs/tmp/lc-v1/test"))
    two = commands.add_parser("game")
    two.add_argument("record", type=Path)
    two.add_argument("ply", type=int)
    for command in (one, two):
        command.add_argument("--output", type=Path)
        command.add_argument("--port", type=int, default=5210)
    args = parser.parse_args()
    if args.command == "puzzle":
        data, name = puzzle(args.kind, args.number, args.models, args.root), args.kind
        output = args.output or Path(f"runs/tmp/positions/{name}-{args.number}.png")
    else:
        data = game(args.record, args.ply)
        output = args.output or Path(f"runs/tmp/positions/{args.record.stem}-{args.ply}.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    capture(data, output, args.port)
    print(output)


if __name__ == "__main__":
    main()
