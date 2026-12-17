import { expect, it } from "vitest";
import { currentHandSorted, decodeAction, encodeAction, legalActionMask, resetFromOrder, step } from "../game/engine";
import { cardColor, isHandshake } from "../game/cards";
import { PLAY } from "../game/types";
import { expertAction } from "./expert";
import { expertV3Action } from "./expertV3";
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

it("matches JAX Expert v3 throughout the reference rounds", () => {
  const expected = [
    [78,90,78,6,78,72,0,36,5,48,5,90,5,6,65,6,53,6,53,78,49,30,60,66,48,66,52,66,64,54,60,54,84,54,6,54,6,54,6,54,6,54,6,42,6,30,6,42,6,54,6,66,6,66,6,54,6,42,8,42,50,42,50,78,36,90,38,78,24,6],
    [12,72,54,72,24,18,90,0,0,0,48,12,48,12,36,12,48,12,90,24,78,12,54,12,12,24,90,66,78,54,12,54,24,54,48,42,60,42,60,42,0,6,6,6,6,6,6,6,6,24,6,24,6,12,6,24,30,25,18,25,6,17,6,0,6],
    [36,24,30,36,36,36,48,78,60,36,46,78,42,78,42,0,42,0,30,66,30,54,24,24,12,24,0,24,24,42,36,54,42,78,42,30,6,66,30,42,6,42,18,42,6],
  ];
  fixtures.forEach(({ deck, actions }, round) => {
    let state = resetFromOrder(deck);
    actions.forEach((action, turn) => {
      expect(expertV3Action(state)).toBe(expected[round][turn]);
      state = step(state, action);
    });
  });
});
