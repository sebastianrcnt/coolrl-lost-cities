"""Draw the complete public boards of the Card Ordering reference in one figure."""

import subprocess
from pathlib import Path

import jax
import numpy as np

from lost_cities_jax import engine
from lost_cities_jax.types import CARDS_PER_COLOR, LOC_P0_BOARD, LOC_P1_BOARD
from scripts.paper_position import compile_figure, rank

from .card_ordering import CASE_NAME, COLORS, RED_4, RED_9, Case

INKS = ("scarlet", "ocean", "forest", "amber", "plum")
HEADER = r"""\font\regular="Noto Sans CJK KR" at 10pt
\font\smallkr="Noto Sans CJK KR" at 9pt
\font\strong="Noto Sans CJK KR/B" at 10pt
\font\heading="Noto Sans CJK KR/B" at 12pt
\font\headline="Noto Sans CJK KR/B" at 17pt
\definecolor{ink}{HTML}{142D42}%
\definecolor{muted}{HTML}{4A6274}%
\definecolor{linecolor}{HTML}{D3DEE6}%
\definecolor{back}{HTML}{F0F4F7}%
\definecolor{scarlet}{HTML}{B2323A}%
\definecolor{ocean}{HTML}{2462A3}%
\definecolor{forest}{HTML}{137453}%
\definecolor{amber}{HTML}{985B00}%
\definecolor{plum}{HTML}{76459D}%
\definecolor{correct}{HTML}{006750}%
\definecolor{mint}{HTML}{E4F5EF}%
\begin{tikzpicture}[inner sep=0pt,outer sep=0pt,text=ink,font=\regular,
   tile/.style={rounded corners=1.5pt,line width=.55pt,minimum width=.47cm,
     minimum height=.64cm,font=\strong}]
\path[use as bounding box] (0,0) rectangle (22,12.6);
\node[anchor=west,font=\strong,text=correct] at (.5,12.15) {LCSC v1   /   01   CARD ORDERING};
\node[anchor=east,font=\smallkr,text=muted] at (21.5,12.15) {3라운드   ·   내 차례   ·   상대 손패 8장 비공개};
\node[anchor=west,font=\strong] at (.5,10.80) {빨강 4와 9 중 무엇을 먼저 낼까?};
\node[anchor=east,font=\regular,text=muted] at (21.5,10.80) {두 사람 모두 덱에서만 뽑는다.};
\draw[linecolor] (11,10.2) -- (11,.95);
"""


def tiles(cards, anchor, y, *, align="center", hand=False, pile=False):
    """Discards read bottom to top. The solid tile is the exposed card."""
    step = 0.95 if hand else 0.54
    offset = {"left": 0, "center": 0.5, "right": 1}[align] * (len(cards) - 1)
    for i, card in enumerate(cards):
        x = anchor + step * (i - offset)
        ink = INKS[card // CARDS_PER_COLOR]
        solid = pile and i == len(cards) - 1
        fill, text = (ink, "white") if solid else (f"{ink}!7", ink)
        size = r",minimum width=.78cm,minimum height=.95cm,font=\heading" if hand else ""
        yield (
            rf"\node[tile,draw={ink},fill={fill},text={text}{size}] "
            rf"at ({x:.2f},{y:.2f}) {{{rank(card)}}};"
        )


def panel(pos: Case, side: int):
    board = jax.device_get(pos.state.round)
    mine, theirs = map(int, engine.board_score(pos.state.round))
    own = np.flatnonzero(board.card_loc == LOC_P0_BOARD)
    rival = np.flatnonzero(board.card_loc == LOC_P1_BOARD)
    turns = "나 → 상대 → 나" if side == 0 else "나 → 종료"
    label = ("A   대조군", "B   비교군")[side]
    yield rf"\begin{{scope}}[xshift={0.5 + side * 10.8}cm]"
    yield r"\fill[back,rounded corners=3pt] (0,9.33) rectangle (10.2,10.25);"
    yield rf"\node[anchor=west,font=\heading] at (.25,9.79) {{{label}}};"
    yield rf"\node[font=\heading,text=correct] at (5.1,9.79) {{덱 {pos.deck}장}};"
    yield rf"\node[anchor=east,font=\strong] at (9.95,9.79) {{{turns}}};"
    yield rf"\node[anchor=west,font=\strong] at (1.48,8.87) {{상대 원정 · {theirs}점}};"
    yield r"\node[font=\strong] at (5.85,8.87) {버림 더미};"
    yield rf"\node[anchor=east,font=\strong] at (9.85,8.87) {{내 원정 · {mine}점}};"
    for c, name in enumerate(COLORS):
        y = 8.10 - c * 0.91
        yield rf"\node[anchor=west,text={INKS[c]},font=\strong] at (.13,{y}) {{{name}}};"
        yield from tiles(rival[rival // CARDS_PER_COLOR == c][::-1], 1.72, y, align="left")
        yield from tiles(board.pile[c, : board.pile_len[c]], 5.85, y, pile=True)
        yield from tiles(own[own // CARDS_PER_COLOR == c], 9.61, y, align="right")
    yield r"\draw[linecolor] (0,3.91) -- (10.2,3.91);"
    yield r"\node[anchor=west,font=\strong] at (.13,3.15) {내 손패};"
    yield from tiles(pos.hand, 6, 3.15, hand=True)
    yield r"\draw[linecolor] (0,2.39) -- (10.2,2.39);"
    for i, card in enumerate((RED_4, RED_9)):
        y = 1.96 - i * 0.74
        action = pos.play(card)
        correct = action == pos.answer
        gain = pos.gains[action]
        next_turn = ("이후 9 내기", "이후 4 불가")[i] if side == 0 else "라운드 종료"
        if correct:
            yield rf"\fill[mint,rounded corners=2pt] (0,{y - 0.33}) rectangle (10.2,{y + 0.33});"
            yield rf"\node[text=correct] at (7.84,{y}) {{$\checkmark$}};"
        style = r"font=\strong,text=correct" if correct else r"font=\regular,text=muted"
        yield rf"\node[anchor=west,{style}] at (.25,{y}) {{{pos.describe(action)}}};"
        yield rf"\node[{style}] at (5.1,{y}) {{{next_turn}}};"
        yield rf"\node[anchor=east,{style}] at (9.95,{y}) {{+{gain}점}};"
    yield r"\end{scope}"


def figure(positions):
    yield HEADER
    yield rf"\node[anchor=west,font=\headline] at (.5,11.51) {{{CASE_NAME}}};"
    for side, pos in enumerate(positions):
        yield from panel(pos, side)
    yield (
        r"\node[anchor=west,font=\smallkr,text=muted] at (.5,.40) "
        r"{W는 투자 카드다. 버림 더미에서 진하게 채운 카드가 맨 위에 있다.};"
    )
    yield (
        r"\node[anchor=east,font=\smallkr,text=muted] at (21.5,.40) "
        r"{아래 점수는 지금부터 라운드가 끝날 때까지 얻는 추가 점수다.};"
    )
    yield r"\end{tikzpicture}%"


def render(positions, output: Path, tectonic: Path):
    if output.suffix != ".png":
        raise ValueError("Expected a .png output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    tex = output.with_suffix(".tex")
    tex.write_text("\n".join(figure(positions)) + "\n", encoding="utf-8")
    compile_figure(tectonic, tex)
    subprocess.run(
        [
            "pdftocairo",
            "-png",
            "-singlefile",
            "-scale-to",
            "2200",
            tex.with_suffix(".pdf"),
            tex.with_suffix(""),
        ],
        check=True,
    )
