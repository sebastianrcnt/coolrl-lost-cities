import { cardColor, cardValue } from "./cards";
import { cardsOnBoard, currentHandSorted, decodeAction } from "./engine";
import { matchScore, roundScore } from "./match";
import type { SavedFrame } from "./persistence";
import { PLAY } from "./types";

const colors = ["빨강", "파랑", "초록", "노랑", "보라"];
const seats = ["나", "상대"];
const name = (id: number) => colors[cardColor(id)] + (cardValue(id) === "H" ? "투자" : cardValue(id));
const list = (cards: number[]) => cards.map(name).join(" ") || "없음";

/** Include the full deal for retrospective analysis, but no future actions in position mode. */
export function caseReport(frames: SavedFrame[], index: number, full: boolean): string {
  const selected = frames[index].state;
  const board = selected.round;
  const end = full ? frames.length - 1 : index;
  const last = frames[end].state;
  const lines = [
    `로스트 시티 · ${selected.totalRounds}라운드제 · ${full ? "전체 기보" : "선택 국면까지"}`,
    "분석용 전체 정보 (상대 손패와 덱 순서 포함). 실제 선택과 대안을 비교하고 전략 평가에 보탤 사례를 짚어 주세요.",
    "원정당 비용 20점, 투자 장수+1배, 8장 이상 추가 20점. 목표는 누적 점수 차 극대화.",
    "",
    `선택 국면 · ${selected.roundIdx + 1}R ${board.stepCount}수 후 · ${selected.done ? "대국 종료" : selected.roundComplete ? "라운드 종료" : seats[board.toMove] + " 차례"}`,
    `점수 (나 / 상대) · 이번 라운드 ${roundScore(selected).join(" / ")} · 누적 ${matchScore(selected).join(" / ")}`,
  ];
  for (const seat of [0, 1] as const) {
    const hand = currentHandSorted(board, seat);
    lines.push(`${seats[seat]} 손패 · ${list(hand)}`,
      `${seats[seat]} 공개 손패 · ${list(hand.filter(c => board.handPublic[c]))}`,
      `${seats[seat]} 원정 · ${list(colors.flatMap((_, c) => cardsOnBoard(board, seat, c)))}`);
  }
  lines.push("버림 더미 (위부터)", ...board.piles.map((pile, i) => colors[i] + " · " + list([...pile].reverse())),
    `남은 덱 ${60 - board.drawPtr}장 (다음 장부터) · ${list(board.deckOrder.slice(board.drawPtr))}`,
    "", "기보 · ★는 선택 국면");
  for (let i = 0; i <= end; i++) {
    const { state, move } = frames[i];
    if (!move) {
      lines.push(`[${state.roundIdx + 1}R 시작] ${seats[state.round.toMove]} 선공`);
      if (full) for (const seat of [0, 1] as const) {
        lines.push(`${seats[seat]} 첫 손패 · ${list(currentHandSorted(state.round, seat))}`);
      }
    } else {
      const prev = frames[i - 1].state.round;
      const { handSlot, placeType, drawSource } = decodeAction(move.action);
      const played = currentHandSorted(prev, move.player)[handSlot];
      const drawn = drawSource ? prev.piles[drawSource - 1].at(-1)! : prev.deckOrder[prev.drawPtr];
      const from = drawSource ? colors[drawSource - 1] + " 더미" : "덱";
      lines.push(`${state.round.stepCount}수 ${seats[move.player]} · ${name(played)} ${placeType === PLAY ? "원정" : "버림"} → ${from}에서 ${name(drawn)}`);
      if (state.roundComplete || state.done) lines.push("라운드 점수 " + roundScore(state).join(" / "));
    }
    if (i === index) lines.push("★ 선택 국면");
  }
  lines.push(`${last.done ? "최종" : "기록 시점"} 누적 점수 (나 / 상대) · ${matchScore(last).join(" / ")}`);
  return lines.join("\n");
}
