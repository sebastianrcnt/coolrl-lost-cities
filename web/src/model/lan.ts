import { currentHandSorted, decodeAction } from "../game/engine";
import { matchLegalActionMask, matchScore, type MatchState } from "../game/match";
import { matchObservation } from "../game/matchObservation";
import { sampleLegal, turnDraw } from "./sample";

export const lan = import.meta.env.VITE_LAN_CARD === "1";
const searchSite = import.meta.env.VITE_LAN_UPDATES === "3000";
export const selectable = lan && searchSite && import.meta.env.VITE_LAN_PURE === "1";
export const opponents = [
  { id: "pure1000", name: "Pure MLP PPO1000", label: "연습 · Pure MLP PPO1000" },
  { id: "pure3000", name: "Pure MLP PPO3000", label: "도전 · Pure MLP PPO3000" },
  { id: "f-060-3000-stock10", name: "F PPO3000", label: "강적 · F PPO3000 + 종반 탐색" },
];
const requested = selectable ? new URLSearchParams(window.location.search).get("bot") : null;
export const selected = opponents.find(o => o.id === requested) ?? opponents[2];
export const lateSearch = searchSite && selected.id === "f-060-3000-stock10";
const pure = selectable && !lateSearch ? selected.id : undefined;
export const updates = pure ? Number(pure.slice(4)) : searchSite ? 3000
  : import.meta.env.VITE_LAN_UPDATES === "10000" ? 10000 : 5000;
const pending = updates === 5000 ? "lost-cities.pending-move." : `lost-cities.pending-${pure ?? updates}.`;
const queues = selectable ? ["3000", "pure1000", "pure3000"].map(id => `lost-cities.pending-${id}.`) : [pending];
export function newId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),
    b => b.toString(16).padStart(2, "0")).join("");
}

export async function post(endpoint: string, body: string) {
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

export function pureObservation(match: MatchState, p: number = match.round.toMove) {
  const obs = matchObservation(match, p);
  const carry = Math.min(2, Math.max(-2, (match.carry[p] - match.carry[1 - p]) / 75));
  return [...obs.slice(0, 421), obs[422], carry, ...obs.slice(464, 467)];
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
    const obs = pure ? pureObservation(match) : Array.from(matchObservation(match, match.round.toMove));
    const response = await post(`/api/${pure ?? updates}/logits`, JSON.stringify(obs));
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
    id, game, seed, updates, opponent: pure, time: new Date().toISOString(), mode: before.totalRounds,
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
      const key = Object.keys(localStorage).find(k => queues.some(prefix => k.startsWith(prefix)));
      if (!key) break;
      const body = localStorage.getItem(key);
      if (!body) continue;
      const { opponent, updates: version } = JSON.parse(body);
      const endpoint = selectable && (opponent === "pure1000" || opponent === "pure3000")
        ? `/api/${opponent}/move`
        : version === (searchSite ? 3000 : updates) ? `/api/${version}/move` : "/api/move";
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
