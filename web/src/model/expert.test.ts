import { expect, it } from "vitest";
import { currentHandSorted, decodeAction, encodeAction, legalActionMask, resetFromOrder, step } from "../game/engine";
import { cardColor, isHandshake } from "../game/cards";
import { PLAY } from "../game/types";
import { expertAction } from "./expert";
import fixtures from "./expert-fixture.json";

// Reference actions from JAX expert_action, both seats, with mixed and self-play trajectories.
it("matches JAX on every decision of the reference rounds", () => {
  for (const {deck, expected, actions} of fixtures) {
    let state = resetFromOrder(deck);
    for (const [i, action] of actions.entries()) {
      expect(expertAction(state)).toBe(expected[i]);
      state = step(state, action);
    }
    expect(state.done).toBe(true);
  }
});

it("v2 only lowers the numeric card while keeping the expedition and draw", () => {
  let changed = 0;
  for (const {deck, expected, actions} of fixtures) {
    let state = resetFromOrder(deck);
    for (const [i, action] of actions.entries()) {
      const {handSlot, placeType, drawSource} = decodeAction(expected[i]);
      const hand = currentHandSorted(state);
      const mask = legalActionMask(state);
      const v2 = expertAction(state, true);
      const slot = hand.findIndex((card, j) => !isHandshake(card) &&
        cardColor(card) === cardColor(hand[handSlot]) && mask[encodeAction(j, PLAY, drawSource)]);
      if (placeType === PLAY && !isHandshake(hand[handSlot])) {
        expect(v2).toBe(encodeAction(slot, PLAY, drawSource));
      } else {
        expect(v2).toBe(expected[i]);
      }
      if (v2 !== expected[i]) changed++;
      state = step(state, action);
    }
  }
  expect(changed).toBeGreaterThan(0);
});
