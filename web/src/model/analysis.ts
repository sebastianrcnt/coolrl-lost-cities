import { cardName, COLOR_NAMES } from "../game/cards";
import { currentHandSorted, decodeAction } from "../game/engine";
import { matchAdvanceRound, matchLegalActionMask, matchScore, type MatchState } from "../game/match";
import { PLAY } from "../game/types";
import { matchObservation } from "../game/matchObservation";
import { bundled } from "./catalog";
import { lan, post, pureObservation, searchView } from "./lan";

// Experimental hints and position estimates. Everything is computed from seat
// zero's public view, so nothing hidden can show through. The LAN build asks its
// server, any other build runs both models in the browser.

/** Name of the second adviser. */
export const adviser = lan ? "F PPO3000" : "색 트랜스포머 PPO3000";

async function analyze(observations: number[][]): Promise<{ logits: number[][]; values: number[] }> {
  if (lan) return (await post("/api/analysis/pure", JSON.stringify(observations))).json();
  const { loadAnalyst, run } = await import("./policy");
  const session = await loadAnalyst(bundled("analyst-pure3000"));
  const result = await run(session, Float32Array.from(observations.flat()), observations.length);
  const logits = Array.from(result.logits.data as Float32Array);
  return {
    logits: observations.map((_, i) => logits.slice(96 * i, 96 * (i + 1))),
    values: Array.from(result.values.data as Float32Array),
  };
}

export interface Move {
  label: string;
  p: number;
  /** Mean final score margin over the sampled deals (F late search only). */
  margin: number | null;
}

export interface Evaluation {
  /** Expected final score margin, seat zero minus seat one. */
  margin: number;
  /** Policy logits of the analyst. Meaningful when seat zero is to move. */
  logits: number[];
}

export function moveLabel(match: MatchState, action: number): string {
  const { handSlot, placeType, drawSource } = decodeAction(action);
  const card = cardName(currentHandSorted(match.round)[handSlot]);
  const place = placeType === PLAY ? "원정" : "버림";
  const draw = drawSource === 0 ? "덱" : `${COLOR_NAMES[drawSource - 1]} 버림패`;
  return `${card} ${place} → ${draw} 뽑기`;
}

/** Identical cards (two handshakes of a colour) make identical moves: merge them. */
function merge(match: MatchState, moves: { action: number; p: number; margin: number | null }[]): Move[] {
  const merged = new Map<string, Move>();
  for (const { action, p, margin } of moves) {
    const label = moveLabel(match, action);
    const old = merged.get(label);
    if (old) old.p += p;
    else merged.set(label, { label, p, margin });
  }
  return [...merged.values()];
}

export function policyMoves(match: MatchState, logits: number[]): Move[] {
  const legal = matchLegalActionMask(match);
  const max = Math.max(...logits.filter((_, i) => legal[i]));
  const weights = logits.map((z, i) => legal[i] ? Math.exp(z - max) : 0);
  const total = weights.reduce((sum, w) => sum + w, 0);
  const moves = weights.flatMap((w, action) =>
    legal[action] ? [{ action, p: w / total, margin: null }] : []);
  return merge(match, moves).sort((a, b) => b.p - a.p);
}

export async function evaluate(matches: MatchState[]): Promise<Evaluation[]> {
  const results: Evaluation[] = [];
  for (let start = 0; start < matches.length; start += 16) {
    const chunk = matches.slice(start, start + 16);
    // A finished round is never seen in training; judge the next deal instead.
    const seen = chunk.map(m => m.roundComplete && !m.done ? matchAdvanceRound(m) : m);
    const { logits, values } = await analyze(seen.map(m => pureObservation(m, 0)));
    chunk.forEach((match, i) => {
      const [mine, theirs] = matchScore(seen[i]);
      results.push({ margin: mine - theirs + (match.done ? 0 : values[i]), logits: logits[i] });
    });
  }
  return results;
}

/** The second adviser's moves. F's search reorders its four when the deck is short. */
export async function searchMoves(match: MatchState): Promise<Move[]> {
  if (!lan) {
    const { loadAnalyst, run } = await import("./policy");
    const session = await loadAnalyst(bundled("colors3000"));
    const { logits } = await run(session, matchObservation(match, 0));
    return policyMoves(match, Array.from(logits.data as Float32Array));
  }
  const response = await post("/api/analysis/f", JSON.stringify(searchView(match)));
  const { candidates } = await response.json();
  return merge(match, candidates).sort((a, b) =>
    a.margin !== null && b.margin !== null ? b.margin - a.margin : b.p - a.p);
}
