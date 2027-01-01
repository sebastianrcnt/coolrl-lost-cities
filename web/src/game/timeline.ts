import { decodeAction } from "./engine";
import { matchAdvanceRound, matchFromOrders, matchLegalActionMask, matchStep } from "./match";
import type { SavedFrame } from "./persistence";
import { matchFromSeed, normalizeSeed } from "./random";

export const emptySelection = { handSlot: null, placeType: null };

export interface RecordEntry {
  game: string;
  seed: string;
  mode: 1 | 3;
  actions: number[];
  time: string;
  done: boolean;
}

// Old saves also contain intermediate clicks. Only retain turns and deals.
export function timeline(frames: SavedFrame[]): SavedFrame[] {
  return frames.filter((f, i) => !i || f.move || f.state.roundIdx !== frames[i-1].state.roundIdx)
    .map(f => ({ ...f, selection: emptySelection }));
}

/** The card and place of a move, without its draw. */
export function placement(action: number): SavedFrame["selection"] {
  const { handSlot, placeType } = decodeAction(action);
  return { handSlot, placeType };
}

/** Position before the human's last move of the current round, or -1. */
export function previousDecision(frames: SavedFrame[]): number {
  const round = frames[frames.length - 1].state.roundIdx;
  for (let i = frames.length - 1; i > 0 && frames[i].state.roundIdx === round; i--) {
    if (frames[i].move?.player === 0) return i - 1;
  }
  return -1;
}

/** A stop of the review: a frame, or that frame after the next move's card is placed but
 *  before its draw. */
export interface ReviewStep {
  index: number;
  placed: boolean;
}

export function reviewSteps(frames: SavedFrame[]): ReviewStep[] {
  return frames.flatMap((_, index) => frames[index + 1]?.move
    ? [{ index, placed: false }, { index, placed: true }] : [{ index, placed: false }]);
}

export function replay(entry: RecordEntry): SavedFrame[] {
  if (!entry?.seed || typeof entry.seed !== "string" || normalizeSeed(entry.seed) !== entry.seed ||
      ![1, 3].includes(entry.mode) ||
      !Array.isArray(entry.actions) || entry.actions.length > 1200) throw new Error("Invalid game");
  const { deckOrders, coinFlips } = matchFromSeed(entry.seed);
  let state = matchFromOrders(deckOrders, coinFlips, entry.mode);
  const frames: SavedFrame[] = [{ state, selection: emptySelection }];
  for (const action of entry.actions) {
    if (state.roundComplete) {
      state = matchAdvanceRound(state);
      frames.push({ state, selection: emptySelection });
    }
    if (!Number.isInteger(action) || !matchLegalActionMask(state)[action]) throw new Error("Invalid move");
    const player = state.round.toMove;
    state = matchStep(state, action);
    frames.push({ state, selection: emptySelection, move: { player, action } });
  }
  return frames;
}
