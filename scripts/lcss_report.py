"""Draw the LCSS v2 test scores as a paper-style PDF.

    uv run python -m scripts.lcss_report --compile TECTONIC SCORES.json ...

Reads the files that ``scripts.lcss score --output`` writes. Model names are NAME or NAME-SEED.
"""

import argparse
import json
import statistics
import subprocess
from pathlib import Path

AREAS = ("score A", "opening A", "opening B", "timing B", "denial B", "finish B")
HEADS = ("Scoring", "Opening", "Opening", "Timing", "Denial", "Finish")
GROUPS = (
    ("Rule-based", (("v5", r"Expert V5$^\ast$"), ("v4", r"Expert V4$^\ast$"))),
    (
        "PPO, 3{,}000 updates",
        (
            ("mean", "No attention"),
            ("attn", "Transformer"),
            ("G", "Deep Sets G"),
            ("F", "Deep Sets F"),
        ),
    ),
    (
        "PPO, 1{,}000 updates",
        (
            ("noattn1k", "No attention"),
            ("attn1k", "Transformer"),
            ("others", "Deep Sets G"),
            ("mean1k", "Deep Sets C"),
            ("standard", "Standard MLP"),
            ("card", "MLP, card head"),
            ("pure", "Pure MLP"),
        ),
    ),
)
# Trained in another batch than the five matched seeds. Listed, but not averaged.
APART = {("attn", "1"), ("attn", "3")}


def read(paths):
    """{family: {seed: {area: (item hits, items, set hits, sets)}}}"""
    out = {}
    for path in paths:
        data = json.loads(path.read_text())
        if data["split"] != "test":
            raise ValueError(f"{path} is not from the test bank")
        for model, result in data["results"].items():
            name, _, seed = model.partition("-")
            # The 1,000-update file calls Deep Sets C "mean", as its training run did.
            if name == "mean" and "pure-1" in data["results"]:
                name = "mean1k"
            row = {}
            for area in AREAS:
                r = result[area]
                row[area] = (
                    round(r["item"] * r["items"]), r["items"],
                    round(r["set"] * r["sets"]), r["sets"],
                )  # fmt: skip
            out.setdefault(name, {})[seed] = row
    return out


def total(row, areas, at):
    return sum(row[a][at] for a in areas), sum(row[a][at + 1] for a in areas)


COLUMNS = [(a,) for a in AREAS] + [
    tuple(a for a in AREAS if a.endswith("A")),
    tuple(a for a in AREAS if a.endswith("B")),
    AREAS,
]


def rates(runs, name, areas, at):
    """Percent for each seed that enters the mean."""
    return [
        100 * total(row, areas, at)[0] / total(row, areas, at)[1]
        for seed, row in sorted(runs.items())
        if (name, seed) not in APART
    ]


def summary(data, at):
    any_row = next(iter(data["v4"].values()))
    sizes = " & ".join(str(total(any_row, c, at)[1]) for c in COLUMNS)
    yield r"\begin{tabular}{@{}lc*{6}{r}@{\hspace{1.6em}}*{3}{r}@{}}\toprule"
    yield " & & " + " & ".join(HEADS) + r" & All & All & All \\"
    yield r"Policy & $n$ & A & A & B & B & B & B & A & B & A+B \\"
    yield (
        rf"\textit{{Questions}} & & {sizes} \\"
        if at == 0
        else (rf"\textit{{Twin sets}} & & {sizes} \\")
    )
    for title, families in GROUPS:
        yield rf"\midrule\multicolumn{{11}}{{@{{}}l}}{{\textit{{{title}}}}}\\"
        table = {name: [rates(data[name], name, c, at) for c in COLUMNS] for name, _ in families}
        best = [
            max(
                (round(statistics.mean(t[k]), 1) for t in table.values() if len(t[k]) > 1),
                default=0,
            )
            for k in range(len(COLUMNS))
        ]  # One seed is not enough for a best mark.
        for name, label in families:
            cells = []
            for k, x in enumerate(table[name]):
                mean = statistics.mean(x)
                text = f"{mean:.1f}"
                if len(x) > 1 and round(mean, 1) == best[k]:
                    text = rf"\textbf{{{text}}}"
                if len(x) > 1:
                    text += rf"\,{{\scriptsize$\pm$\,{statistics.stdev(x):.1f}}}"
                cells.append(text)
            yield rf"\quad {label} & {len(table[name][0])} & " + " & ".join(cells) + r" \\"
    yield r"\bottomrule\end{tabular}"


def figure(data):
    """Set accuracy by area. A circle is one seed and a bar is the mean."""
    width, gap, step = 2.15, 0.5, 0.36
    rows, y = [], 0.0
    for title, families in GROUPS:
        rows.append((y, None, title))
        y -= step
        for name, label in families:
            rows.append((y, name, label))
            y -= step
        y -= 0.12
    bottom = y + step * 0.4
    yield r"\begin{tikzpicture}[font=\footnotesize,line width=0.4pt]"
    for at, name, label in rows:
        text = rf"\textit{{{label}}}" if name is None else label
        yield rf"\node[anchor=west,inner sep=0] at ({0 if name is None else 0.15},{at:.2f}) {{{text}}};"
    for k, area in enumerate(AREAS):
        left = 2.55 + k * (width + gap)
        yield (
            rf"\node[anchor=south] at ({left + width / 2:.2f},0.16)"
            rf" {{{HEADS[k]} ({area[-1]})}};"
        )
        for tick in (0, 50, 100):
            x = left + width * tick / 100
            yield rf"\draw[black!18] ({x:.2f},0.12) -- ({x:.2f},{bottom:.2f});"
            yield rf"\node[anchor=north,font=\scriptsize] at ({x:.2f},{bottom:.2f}) {{{tick}}};"
        for at, name, _ in rows:
            if name is None:
                continue
            x = rates(data[name], name, (area,), 2)
            ink = "black!60" if name in ("v4", "v5") else "blue!55!black"
            for v in x:
                yield (
                    rf"\draw[{ink},fill={ink},fill opacity=0.25]"
                    rf" ({left + width * v / 100:.3f},{at:.2f}) circle (0.055);"
                )
            m = left + width * statistics.mean(x) / 100
            yield rf"\draw[{ink},line width=1.1pt] ({m:.3f},{at - 0.12:.2f}) -- ({m:.3f},{at + 0.12:.2f});"
    yield (
        rf"\node[anchor=north] at ({2.55 + 3 * (width + gap) - gap / 2:.2f},{bottom - 0.3:.2f})"
        r" {Twin sets answered correctly (\%)};"
    )
    yield r"\end{tikzpicture}"


def models(data):
    row = next(iter(data["v4"].values()))
    groups = [("score A",), ("opening A", "opening B"), ("timing B",), ("denial B",), ("finish B",)]
    heads = ("Scoring", "Opening", "Timing", "Denial", "Finish")
    yield r"\begin{tabular}{@{}lr*{5}{rr}rrrr@{}}\toprule"
    yield (
        r" & & "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{h}}}" for h in heads)
        + r" & \multicolumn{4}{c}{All}\\"
    )
    yield r"Policy & Seed" + " & Q & S" * 5 + r" & Q & \% & S & \% \\"

    def cells(r):
        out = [str(total(r, g, at)[0]) for g in groups for at in (0, 2)]
        for at in (0, 2):
            hit, size = total(r, AREAS, at)
            out += [str(hit), f"{100 * hit / size:.1f}"]
        return " & ".join(out)

    full = {a: (v[1], v[1], v[3], v[3]) for a, v in row.items()}
    yield rf"\textit{{Maximum}} & & {cells(full)} \\"
    for title, families in GROUPS:
        yield rf"\midrule\multicolumn{{16}}{{@{{}}l}}{{\textit{{{title}}}}}\\"
        for name, label in families:
            for i, (seed, r) in enumerate(
                sorted(data[name].items(), key=lambda kv: int(kv[0] or 0))
            ):
                mark = r"$^\dagger$" if (name, seed) in APART else ""
                who = rf"\quad {label}" if i == 0 else ""
                yield rf"{who} & {seed or '--'}{mark} & {cells(r)} \\"
    yield r"\bottomrule\end{tabular}"


PAGE = r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage{mathptmx,amssymb,booktabs,tikz,caption}
\usepackage[a4paper,margin=1.5cm]{geometry}
\captionsetup{font=small,labelfont=bf,justification=justified,singlelinecheck=false}
\setlength\tabcolsep{4.2pt}\pagestyle{empty}\setlength\parindent{0pt}
\makeatletter\setlength\@fptop{0pt}\makeatother
\begin{document}
\begin{figure}[t!]\centering
%(figure)s
\caption{\textbf{LCSS v2 test bank, twin-set accuracy by area.} A twin set holds two or three
positions that share four options; it counts only if every position is answered correctly. Circles are training
seeds and bars are means. Answers in A are computed from the rules. Answers in B are estimated by
playouts of reference players. $^\ast$The rule of V5 was a reference for all B questions and that of V4 for
Finish, which favors them there. No position has more than 26 cards left in the 44-card deck.}
\end{figure}
\begin{table}[t!]\centering\footnotesize
\caption{\textbf{Twin-set accuracy (\%%).} Mean\,$\pm$\,SD over $n$ training seeds. Bold marks the
highest mean over five seeds at each training length. Guessing solves a pair with probability 6.25\%%.}
%(sets)s
\end{table}
\begin{table}[t!]\centering\footnotesize
\caption{\textbf{Question accuracy (\%%).} As above, with every position counted separately.
Guessing gives 25\%%.}
%(items)s
\end{table}
\clearpage
\begin{table}[t!]\centering\scriptsize\renewcommand\arraystretch{0.93}
\caption{\textbf{Every scored policy.} Correct questions (Q) and correct twin sets (S).
$^\ast$Reference player, see Fig.~1. $^\dagger$Trained separately from the five matched seeds and left out of
the means. The fourteen 3{,}000-update policies were fixed before scoring. The rule-based players and the
1{,}000-update policies were added afterwards, with all of their seeds. A 3{,}000-update Pure MLP was also a
reference for the B questions, which may favor the Pure MLP.}
%(models)s
\end{table}
\end{document}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("scores", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("runs/tmp/lcss/lcss-v2-test.tex"))
    parser.add_argument("--compile", type=Path, metavar="TECTONIC")
    args = parser.parse_args()
    data = read(args.scores)
    parts = dict(
        figure="\n".join(figure(data)),
        sets="\n".join(summary(data, 2)),
        items="\n".join(summary(data, 0)),
        models="\n".join(models(data)),
    )
    args.output.write_text(PAGE % parts)
    if args.compile:
        subprocess.run([args.compile.resolve(), "-c", "minimal", args.output.name],
                       cwd=args.output.parent, check=True)  # fmt: skip
        print(args.output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
