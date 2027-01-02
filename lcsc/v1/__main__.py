"""Run the single LCSC v1 Card Ordering reference."""

import argparse
from pathlib import Path

from .card_ordering import CASE_NAME, RED_4, RED_9, load, score


def main():
    parser = argparse.ArgumentParser(description=f"Card Ordering · {CASE_NAME}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Replay the two positions and verify the answers")
    evaluate = commands.add_parser("score", help="Compare native checkpoint choices")
    evaluate.add_argument("checkpoints", type=Path, nargs="+")
    draw = commands.add_parser("figure", help="Render the complete public boards")
    draw.add_argument("--compile", type=Path, default=Path("runs/tmp/bin/tectonic"))
    draw.add_argument(
        "--output", type=Path, default=Path("runs/tmp/positions/card-ordering-3-vs-1.png")
    )
    args = parser.parse_args()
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
