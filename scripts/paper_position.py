"""Write a benchmark pair as a TikZ figure one IEEE column wide.

    uv run python -m scripts.paper_position bonus 0 --models color-s1=Transformer

Only the two decisive colors are drawn. Include the .tex file with \\input in a figure; it needs the
packages tikz and amssymb. With --compile and the path of tectonic, a cropped PDF and an SVG in the
paper's font are made as well. Models are predictions of scripts.strategy_bench and their labels.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

from scripts.show_position import PAIRS, forced_choices, own_moves, test_cases

COLORS = ("Red", "Blue", "Green", "Gold", "Violet")
CARD, STEP, HEIGHT = 0.36, 0.40, 0.50  # Centimeters


def rank(card):
    return "W" if card % 12 < 3 else str(card % 12 - 1)


def score(cards):
    if not cards:
        return 0
    points = sum(card % 12 - 1 for card in cards if card % 12 >= 3) - 20
    wagers = sum(card % 12 < 3 for card in cards)
    return points * (1 + wagers) + 20 * (len(cards) >= 8)


def signed(x):
    return f"$+{x}$" if x > 0 else f"$-{-x}$" if x < 0 else "$0$"


def row(y, label, cards, shade):
    yield rf"\node[anchor=west] at (0,{y:.2f}) {{{label}}};"
    if not cards:
        yield rf"\node[anchor=west,black!55] at (1.0,{y:.2f}) {{not opened}};"
    for i, card in enumerate(cards):
        x = 1.02 + STEP * i + CARD / 2
        yield rf"\node[pcard,fill={shade}] at ({x:.2f},{y:.2f}) {{{rank(card)}}};"


def panel(letter, case, choices):
    a, b, _, deck, actions, slot = case
    moves = own_moves(deck, actions)
    played = [card for card, on in moves if on]
    hand = sorted([*deck[8:16], *deck[17:58:2]][len(moves) :])
    if len(hand) != 8:
        raise ValueError("The mover does not hold eight cards")
    target = next(card for card in hand if card // 12 == a)
    other = next(card for card in hand if card // 12 == b)
    table = {c: sorted(card for card in played if card // 12 == c) for c in (a, b)}

    def gain(card):
        mine = [x for x in played if x // 12 == card // 12]
        return score([*mine, card]) - score(mine)

    options = {("Play", target): gain(target), ("Play", other): gain(other), ("Discard", None): 0}
    # The other cards never beat these three.
    top = max(options.values())
    for card in hand:
        lead = max((x % 12 for x in played if x // 12 == card // 12), default=-1)
        if card % 12 > lead and gain(card) >= top and ("Play", card) not in options:
            raise ValueError("Another card is as good")
    position = len(table[a]) + 1
    yield rf"\node[anchor=west] at (0,0.62) {{\textbf{{({letter})}} {COLORS[a]} holds {position - 1}}};"
    yield from row(0, COLORS[a], table[a], "white")
    yield from row(-0.62, COLORS[b], table[b], "black!12")
    yield r"\draw[black!45] (0.05,-1.00) -- (4.0,-1.00);"
    y = -1.36
    yield rf"\node[anchor=west] at (0,{y}) {{Hand}};"
    for x, card, shade in ((1.20, target, "white"), (1.60, other, "black!12")):
        yield rf"\node[pcard,fill={shade}] at ({x},{y}) {{{rank(card)}}};"
    yield rf"\node[anchor=west] at (1.84,{y}) {{and 6 others}};"
    y = -1.98
    for (verb, card), value in options.items():
        if verb == "Discard" and value < top:
            continue
        name = (
            f"{verb} {COLORS[card // 12]} {rank(card)}" if card is not None else "Discard any card"
        )
        best = value == top
        text = rf"\textbf{{{name}}}" if best else name
        points = rf"{{\boldmath{signed(value)}}}" if best else signed(value)
        mark = r"\ $\checkmark$" if best else ""
        yield rf"\node[anchor=west] at (0,{y:.2f}) {{{text}}};"
        yield rf"\node[anchor=east] at (3.35,{y:.2f}) {{{points}}};"
        yield rf"\node[anchor=west] at (3.25,{y:.2f}) {{{mark}}};"
        y -= 0.36
    y -= 0.06
    for label, p in choices.items():
        move = int(p.argmax())
        card, place = hand[move // 12], move % 12 >= 6
        name = "discard" if place else f"{COLORS[card // 12]} {rank(card)}"
        right = (0 if place else gain(card)) == top
        mark = r"$\checkmark$" if right else r"$\times$"
        yield rf"\node[anchor=west] at (0,{y:.2f}) {{\textit{{{label}: {name}}} {mark}}};"
        y -= 0.36


def figure(kind, number, models, root):
    cases = test_cases()
    prob = forced_choices(models, root, len(cases))
    yield f"% {kind} pair {number} of lc-strategy-v1 test, by scripts/paper_position.py"
    yield r"\begin{tikzpicture}[font=\footnotesize,inner sep=1pt,"
    yield (
        rf"  pcard/.style={{draw,line width=0.4pt,rounded corners=1pt,minimum width={CARD}cm,"
        rf"minimum height={HEIGHT}cm,inner sep=0pt}}]"
    )
    for i, side in enumerate(("off", "on")):
        rows = [j for j, case in enumerate(cases) if case[2] == f"{kind}_{side}"]
        at = rows[number]
        choices = {models[name]: p[at] for name, p in prob.items()}
        yield rf"\begin{{scope}}[xshift={4.55 * i}cm]"
        yield from panel("ab"[i], cases[at], choices)
        yield r"\end{scope}"
    yield r"\end{tikzpicture}"


PAGE = r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage{mathptmx,amssymb,tikz}
\pagestyle{empty}
\setlength\parindent{0pt}\setlength\topskip{0pt}
\newsavebox\figurebox
\begin{document}
\sbox\figurebox{\input{%s}}
\setlength\pdfpagewidth{\dimexpr\wd\figurebox+4pt}
\setlength\pdfpageheight{\dimexpr\ht\figurebox+\dp\figurebox+4pt}
\hoffset=\dimexpr2pt-1in\voffset=\dimexpr2pt-1in
\oddsidemargin=0pt\topmargin=0pt\headheight=0pt\headsep=0pt
\shipout\vbox{\usebox\figurebox}
\end{document}
"""


def compile_figure(tectonic, source):
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder, "page.tex")
        page.write_text(PAGE % "figure.tex")
        Path(folder, "figure.tex").write_text(source.read_text())
        subprocess.run([tectonic.resolve(), "-c", "minimal", page.name], cwd=folder, check=True)
        source.with_suffix(".pdf").write_bytes(page.with_suffix(".pdf").read_bytes())
    pdf, svg = source.with_suffix(".pdf"), source.with_suffix(".svg")
    subprocess.run(["pdftocairo", "-svg", pdf, svg], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("kind", choices=PAIRS)
    parser.add_argument("number", type=int, choices=range(160), metavar="0-159")
    parser.add_argument("--models", nargs="*", default=[], metavar="NAME=LABEL")
    parser.add_argument("--root", type=Path, default=Path("runs/tmp/lc-v1/test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compile", type=Path, metavar="TECTONIC")
    args = parser.parse_args()
    models = dict(item.split("=", 1) for item in args.models)
    output = args.output or Path(f"runs/tmp/positions/{args.kind}-{args.number}.tex")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(figure(args.kind, args.number, models, args.root)) + "\n")
    if args.compile:
        compile_figure(args.compile, output)
    print(output)


if __name__ == "__main__":
    main()
