import { describe, expect, it } from "vitest";

import fixture from "./match-parity-fixture.json";
import {
  N_ROUNDS,
  matchFromOrders,
  matchLegalActionMask,
  matchScore,
  matchStep,
  startingPlayer,
  type MatchState,
} from "./match";
import { MATCH_OBS_DIM, matchObservation } from "./matchObservation";
import type { GameState } from "./types";

interface FixtureRow {
  match: {
    round: GameState;
    deckOrders: number[][];
    coinFlips: number[];
    roundIdx: number;
    carry: number[];
    done: boolean;
  };
  player: number;
  observation: number[];
}

const rows = fixture.rows as unknown as FixtureRow[];

function toMatch(row: FixtureRow): MatchState {
  return {
    round: row.match.round,
    deckOrders: row.match.deckOrders,
    coinFlips: row.match.coinFlips,
    roundIdx: row.match.roundIdx,
    carry: [row.match.carry[0], row.match.carry[1]],
    // The fixture is generated from the JAX match, which is always three rounds.
    totalRounds: N_ROUNDS,
    done: row.match.done,
  };
}

function firstLegal(match: MatchState): number {
  const index = matchLegalActionMask(match).findIndex(Boolean);
  if (index < 0) throw new Error("no legal action");
  return index;
}

describe("match observation parity with JAX", () => {
  it("has the dimension the exported model expects", () => {
    expect(MATCH_OBS_DIM).toBe(fixture.obsDim);
    expect(MATCH_OBS_DIM).toBe(501);
  });

  it("reproduces every fixture observation", () => {
    expect(rows.length).toBeGreaterThan(100);
    let worst = 0;
    let worstAt = "";

    for (const [index, row] of rows.entries()) {
      const actual = matchObservation(toMatch(row), row.player);
      expect(actual.length).toBe(row.observation.length);

      for (let i = 0; i < actual.length; i += 1) {
        const delta = Math.abs(actual[i] - row.observation[i]);
        if (delta > worst) {
          worst = delta;
          worstAt = `row ${index}, feature ${i}`;
        }
      }
    }
    // A mismatch here throws nowhere: the ONNX policy consumes the wrong vector
    // and plays worse for reasons nobody can see. So the bar is float32 round-off,
    // not "close enough".
    expect(worst, `largest disagreement at ${worstAt}`).toBeLessThan(1e-5);
  });

  it("covers positions past a round roll-over, with a real carry", () => {
    expect(rows.some((row) => row.match.roundIdx > 0)).toBe(true);
    expect(rows.some((row) => row.match.carry[0] !== row.match.carry[1])).toBe(true);
  });
});

describe("match rules", () => {
  it("plays exactly three rounds and then ends", () => {
    let match = matchFromOrders(rows[0].match.deckOrders, rows[0].match.coinFlips);
    const seen = new Set<number>();

    for (let ply = 0; ply < 1400 && !match.done; ply += 1) {
      seen.add(match.roundIdx);
      match = matchStep(match, firstLegal(match));
    }

    expect(match.done).toBe(true);
    expect(seen).toEqual(new Set([0, 1, 2]));
    expect(match.roundIdx).toBe(N_ROUNDS - 1);
  });

  it("lets whoever has more points begin, and flips a coin when level", () => {
    expect(startingPlayer([60, 10], 1, [1, 1, 1])).toBe(0); // ahead leads, coin ignored
    expect(startingPlayer([10, 60], 1, [0, 0, 0])).toBe(1);
    expect(startingPlayer([30, 30], 1, [0, 0, 0])).toBe(0); // level falls back to the coin
    expect(startingPlayer([30, 30], 1, [1, 1, 1])).toBe(1);
  });

  it("keeps the running total continuous across a round boundary", () => {
    let match = matchFromOrders(rows[0].match.deckOrders, rows[0].match.coinFlips);

    for (let ply = 0; ply < 1400 && !match.done; ply += 1) {
      const before = match.roundIdx;
      const next = matchStep(match, firstLegal(match));
      if (next.roundIdx !== before) {
        // The finished round folds into carry and the fresh board is empty, so
        // the roll-over itself moves nothing.
        expect(matchScore(next)).toEqual([next.carry[0], next.carry[1]]);
      }
      match = next;
    }
    expect(match.done).toBe(true);
  });
});
