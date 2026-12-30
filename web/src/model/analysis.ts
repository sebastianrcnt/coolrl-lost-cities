import { cardName, COLOR_NAMES } from "../game/cards";
import { currentHandSorted, decodeAction } from "../game/engine";
import { matchAdvanceRound, matchLegalActionMask, matchScore, type MatchState } from "../game/match";
import { PLAY } from "../game/types";
import { post, pureObservation, searchView } from "./lan";

// Experimental hints and position estimates. Everything is computed from seat
// zero's public view, so nothing hidden can show through.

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
    const response = await post("/api/analysis/pure",
      JSON.stringify(seen.map(m => pureObservation(m, 0))));
    const { logits, values } = await response.json();
    chunk.forEach((match, i) => {
      const [mine, theirs] = matchScore(seen[i]);
      results.push({ margin: mine - theirs + (match.done ? 0 : values[i]), logits: logits[i] });
    });
  }
  return results;
}

/** F's four candidates; the search reorders them when the deck is short. */
export async function searchMoves(match: MatchState): Promise<Move[]> {
  const response = await post("/api/analysis/f", JSON.stringify(searchView(match)));
  const { candidates } = await response.json();
  return merge(match, candidates).sort((a, b) =>
    a.margin !== null && b.margin !== null ? b.margin - a.margin : b.p - a.p);
}
