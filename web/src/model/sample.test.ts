import { expect, it } from "vitest";
import { sampleLegal, turnDraw } from "./sample";

it("uses masked softmax probabilities even with very large logits", () => {
  const logits = [9999, 1000, 1000 + Math.log(3), 9999];
  const legal = [false, true, true, false];
  const moves = Array.from({length: 1000}, (_, i) => sampleLegal(logits, legal, (i + 0.5) / 1000));
  expect(moves.filter(a => a === 1)).toHaveLength(250);
  expect(moves.filter(a => a === 2)).toHaveLength(750);
  expect(sampleLegal(logits, legal, 0)).toBe(1);
  expect(() => sampleLegal([1], [false], 0)).toThrow();
});

it("replays the same draw and varies across seeds, rounds and turns", () => {
  const first = turnDraw("a", 0, 0);
  expect(turnDraw("a", 0, 0)).toBe(first);
  expect(new Set([first, turnDraw("b", 0, 0), turnDraw("a", 1, 0), turnDraw("a", 0, 2)]).size).toBe(4);
});
