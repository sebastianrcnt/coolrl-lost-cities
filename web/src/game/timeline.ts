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

export function previousDecision(frames: SavedFrame[]): number {
  for (let i = frames.length - 1; i > 0; i--) {
    if (frames[i].move?.player === 0) return i - 1;
  }
  return -1;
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
