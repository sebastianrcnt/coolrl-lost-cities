import { expect, it } from "vitest";
import { boardScore, decodeAction, legalActionMask, resetFromOrder, step } from "../game/engine";
import { deckOrderFromSeed } from "../game/random";
import { DRAW_DECK, N_CARDS } from "../game/types";
import { expertV3Action } from "./expertV3";
import { expertV4Action } from "./expertV4";

it("only changes v3 to improve the score on the last deck draw", () => {
  let changes = 0;
  for (let seed = 0; seed < 32; seed++) {
    let state = resetFromOrder(deckOrderFromSeed(String(seed)));
    while (!state.done) {
      const original = expertV3Action(state);
      const action = expertV4Action(state);
      if (state.drawPtr === N_CARDS - 1 && decodeAction(original).drawSource === DRAW_DECK) {
        const score = (a: number) => boardScore(step(state, a))[state.toMove];
        const scores = legalActionMask(state).flatMap((legal, a) =>
          legal && decodeAction(a).drawSource === DRAW_DECK ? [score(a)] : []);
        expect(decodeAction(action).drawSource).toBe(DRAW_DECK);
        expect(score(action)).toBe(Math.max(...scores));
        if (score(original) === score(action)) expect(action).toBe(original);
        else changes++;
      } else {
        expect(action).toBe(original);
      }
      state = step(state, action);
    }
  }
  expect(changes).toBeGreaterThan(0);
});
