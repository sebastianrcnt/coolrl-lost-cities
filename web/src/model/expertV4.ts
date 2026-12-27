import { boardScore, decodeAction, legalActionMask, previewPlacement } from "../game/engine";
import { DRAW_DECK, N_CARDS, type GameState } from "../game/types";
import { expertV3Action } from "./expertV3";

export function expertV4Action(state: GameState): number {
  const proposed = expertV3Action(state);
  if (state.drawPtr !== N_CARDS - 1 || decodeAction(proposed).drawSource !== DRAW_DECK) {
    return proposed;
  }

  // Compare placements without exposing the last card. Keep v3 on ties.
  const score = (action: number) => {
    const { handSlot, placeType } = decodeAction(action);
    return boardScore(previewPlacement(state, handSlot, placeType))[state.toMove];
  };
  let best = proposed;
  let points = score(best);
  legalActionMask(state).forEach((legal, action) => {
    if (!legal || decodeAction(action).drawSource !== DRAW_DECK) return;
    const candidate = score(action);
    if (candidate > points) {
      best = action;
      points = candidate;
    }
  });
  return best;
}
