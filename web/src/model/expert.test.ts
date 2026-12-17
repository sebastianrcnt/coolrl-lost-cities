import { expect, it } from "vitest";
import { resetFromOrder, step } from "../game/engine";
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
