import { expect, it } from "vitest";
import { matchFromOrders, matchLegalActionMask } from "../game/match";
import { matchFromSeed } from "../game/random";
import { policyMoves } from "./analysis";

it("ranks only legal moves and merges identical ones into one distribution", () => {
  const { deckOrders, coinFlips } = matchFromSeed("hint");
  const match = matchFromOrders(deckOrders, coinFlips, 3);
  const moves = policyMoves(match, Array.from({ length: 96 }, (_, i) => -i / 10));
  expect(moves.length).toBeLessThanOrEqual(matchLegalActionMask(match).filter(Boolean).length);
  expect(new Set(moves.map(m => m.label)).size).toBe(moves.length);
  expect(moves.reduce((sum, m) => sum + m.p, 0)).toBeCloseTo(1);
  expect(moves[0].p).toBeGreaterThanOrEqual(moves[1].p);
});
