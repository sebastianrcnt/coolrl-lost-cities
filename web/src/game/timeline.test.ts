import { describe, expect, it } from "vitest";
import { emptySelection, placement, previousDecision, replay, reviewSteps, timeline } from "./timeline";

const game = {
  seed: "review", mode: 3 as const, game: "test", time: "", done: false,
  actions: Array<number>(46).fill(6), // discard slot zero, draw from deck
};

describe("game history", () => {
  it("keeps both sides of a round transition and all later moves", () => {
    const frames = replay(game);
    expect(frames[44].state.roundComplete).toBe(true);
    expect(frames[45].state.roundIdx).toBe(1);
    expect(frames[45].state.round.stepCount).toBe(0);
    expect(frames[47].state.round.stepCount).toBe(2);
    expect(timeline(frames)).toEqual(frames);
  });

  it("skips old click frames and undoes a human move with or without a reply", () => {
    const frames = replay(game);
    const i = frames.findIndex(f => f.move?.player === 0);
    const click = { state: frames[i - 1].state, selection: { handSlot: 3, placeType: null } };
    const saved = [...frames.slice(0, i), click, frames[i], frames[i + 1]];
    const restored = timeline(saved);
    expect(restored).toHaveLength(i + 2);
    expect(restored[i - 1].selection).toEqual(emptySelection);
    expect(previousDecision(restored)).toBe(i - 1);
    expect(previousDecision(restored.slice(0, -1))).toBe(i - 1);
    expect(previousDecision(restored.slice(0, i))).toBe(-1);
  });

  it("never undoes into an earlier round", () => {
    const frames = replay(game);
    const first = frames.findIndex((f, i) => i > 45 && f.move?.player === 0);
    expect(previousDecision(frames.slice(0, 45))).toBeGreaterThan(0);
    for (let end = 46; end <= first; end++) expect(previousDecision(frames.slice(0, end))).toBe(-1);
    expect(previousDecision(frames.slice(0, first + 1))).toBe(first - 1);
  });

  it("stops the review between placing and drawing, but not at a deal", () => {
    const frames = replay(game);
    const steps = reviewSteps(frames);
    expect(steps.slice(0, 3)).toEqual([
      { index: 0, placed: false }, { index: 0, placed: true }, { index: 1, placed: false },
    ]);
    expect(steps).toHaveLength(frames.length + game.actions.length);
    expect(steps).not.toContainEqual({ index: 44, placed: true });
    expect(placement(6)).toEqual({ handSlot: 0, placeType: 1 });
  });

  it("rejects invalid actions and moves after a single round", () => {
    expect(() => replay({ ...game, actions: [96] })).toThrow();
    expect(() => replay({ ...game, mode: 1 })).toThrow();
  });
});
