import { currentHandSorted, decodeAction } from "../game/engine";
import { matchLegalActionMask, matchScore, type MatchState } from "../game/match";
import { matchObservation } from "../game/matchObservation";
import { sampleLegal, turnDraw } from "./sample";

export const lan = import.meta.env.VITE_LAN_CARD === "1";
export const lateSearch = import.meta.env.VITE_LAN_UPDATES === "3000";
export const updates = lateSearch ? 3000 : import.meta.env.VITE_LAN_UPDATES === "10000" ? 10000 : 5000;
const pending = updates === 5000 ? "lost-cities.pending-move." : `lost-cities.pending-${updates}.`;
export function newId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),
    b => b.toString(16).padStart(2, "0")).join("");
}

async function post(endpoint: string, body: string) {
  const response = await fetch(endpoint, {
    method: "POST", body, headers: { "Content-Type": "application/json" },
    signal: AbortSignal.timeout(15000),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response;
}

// View from the actor's seat. Neither the deal seed nor any hidden assignment
// is sent to the search worker. The archival endpoint is separate.
export function searchView(match: MatchState) {
  const r = match.round;
  const p = r.toMove;
  const loc = r.cardLoc.map((l, i) => {
    if (l === 1 + p) return 1;
    if (l === 2 - p) return r.handPublic[i] ? 2 : 0;
    if (l === 3 + p) return 3;
    if (l === 4 - p) return 4;
    return l;
  });
  return {
    round: match.roundIdx, steps: r.stepCount, ptr: r.drawPtr,
    carry: match.carry[p] - match.carry[1 - p],
    loc, public: r.handPublic, piles: r.piles,
  };
}

export const lanPolicy = {
  async action(match: MatchState, seed: string) {
    if (lateSearch) {
      const response = await post("/api/3000/action", JSON.stringify(searchView(match)));
      const { action } = await response.json();
      if (!Number.isInteger(action) || !matchLegalActionMask(match)[action]) {
        throw new Error("Invalid F action");
      }
      return action;
    }
    const obs = Array.from(matchObservation(match, match.round.toMove));
    const response = await post(`/api/${updates}/logits`, JSON.stringify(obs));
    const logits = await response.json();
    return sampleLegal(logits, matchLegalActionMask(match),
      turnDraw(seed, match.roundIdx, match.round.stepCount));
  },
};

export function recordMove(game: string, seed: string, before: MatchState, after: MatchState,
  actions: number[], action: number) {
  const round = before.round;
  const { handSlot, placeType, drawSource } = decodeAction(action);
  const id = newId();
  const data = {
    id, game, seed, updates, time: new Date().toISOString(), mode: before.totalRounds,
    actions: [...actions, action], round: before.roundIdx + 1, turn: round.stepCount + 1,
    player: round.toMove, action, card: currentHandSorted(round)[handSlot], placeType, drawSource,
    drawn: drawSource === 0 ? round.deckOrder[round.drawPtr] : round.piles[drawSource - 1].at(-1),
    before, score: matchScore(after), roundHistory: after.roundHistory, done: after.done,
  };
  localStorage.setItem(pending + id, JSON.stringify(data));
}

let sending = false;
export async function flushMoves(status: (message: string) => void) {
  if (sending) return;
  sending = true;
  try {
    for (;;) {
      const key = Object.keys(localStorage).find(k => k.startsWith(pending));
      if (!key) break;
      const body = localStorage.getItem(key);
      if (!body) continue;
      const endpoint = JSON.parse(body).updates === updates ? `/api/${updates}/move` : "/api/move";
      const result = await (await post(endpoint, body)).json();
      if (!result.saved) throw new Error("Move was not saved");
      localStorage.removeItem(key);
      status("기보 저장됨");
    }
  } catch {
    status("기보 전송 대기");
  } finally {
    sending = false;
  }
}
