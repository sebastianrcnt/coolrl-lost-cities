"""Run the LCSC v1 references."""

import argparse
from pathlib import Path

from . import basic
from .card_ordering import CASE_NAME, RED_4, RED_9, load, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    opening = commands.add_parser("basic", help="Show or score the four Basic questions")
    opening.add_argument("checkpoints", type=Path, nargs="*")
    commands.add_parser("check", help="Replay the two positions and verify the answers")
    evaluate = commands.add_parser("score", help="Compare native checkpoint choices")
    evaluate.add_argument("checkpoints", type=Path, nargs="+")
    draw = commands.add_parser("figure", help="Render the complete public boards")
    draw.add_argument("--compile", type=Path, default=Path("runs/tmp/bin/tectonic"))
    draw.add_argument(
        "--output", type=Path, default=Path("runs/tmp/positions/card-ordering-3-vs-1.png")
    )
    args = parser.parse_args()
    if args.command == "basic":
        for i, case in enumerate(basic.CASES, 1):
            board = "내 R3 · 상대 B3 · 덱 42장" if case.red_open else "빈 판 · 덱 44장"
            choices = "빨강 내기 중" if case.red_only else "전체 합법 수 중"
            print(f"Basic {i:02} · {case.name}")
            print(board, "·", " ".join(case.hand))
            print(f"{choices} 기준 수  {case.reference} 내기")
        if args.checkpoints:
            states = [basic.load(case) for case in basic.CASES]
            for path in args.checkpoints:
                print(path)
                for i, row in enumerate(basic.score_all(states, path), 1):
                    print(f"  Basic {i:02}", row["move"], "통과" if row["correct"] else "미통과")
        return
    cases = load()
    print(f"Card Ordering · {CASE_NAME}")
    if args.command == "check":
        for case in cases:
            low, high = (case.gains[case.play(c)] for c in (RED_4, RED_9))
            print(
                f"{case.label}  덱 {case.deck}장  4 먼저 +{low}점  9 먼저 +{high}점"
                f"  정답 {case.describe(case.answer)}"
            )
    elif args.command == "score":
        for path in args.checkpoints:
            result = score(cases, path)
            print(path, "통과" if result["both"] else "미통과")
            for label, row in result["choices"].items():
                print(f"  {label}  {row['move']}  P(4) {row['p4']:.2%}  P(9) {row['p9']:.2%}")
    else:
        from .figure import render

        render(cases, args.output, args.compile)
        print(args.output)


if __name__ == "__main__":
    main()
