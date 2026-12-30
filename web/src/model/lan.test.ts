import { afterEach, expect, it, vi } from "vitest";
import { matchFromOrders, matchStep } from "../game/match";
import { currentHandSorted } from "../game/engine";
import { matchFromSeed } from "../game/random";
import { flushMoves, recordMove, searchView, updates } from "./lan";

afterEach(() => vi.unstubAllGlobals());

it("retains unsent actions and retries the same event with its original deal", async () => {
  const items: Record<string, string> = {};
  vi.stubGlobal("localStorage", items);
  Object.defineProperties(items, {
    setItem: { value: (k: string, v: string) => { items[k] = v; } },
    getItem: { value: (k: string) => items[k] },
    removeItem: { value: (k: string) => { delete items[k]; } },
  });
  const send = vi.fn().mockRejectedValueOnce(new Error("offline"))
    .mockResolvedValueOnce(Response.json({ saved: true }));
  vi.stubGlobal("fetch", send);
  const status = vi.fn();
  const { deckOrders, coinFlips } = matchFromSeed("replay");
  const before = matchFromOrders(deckOrders, coinFlips, 3);
  const after = matchStep(before, 6);
  recordMove("a".repeat(32), "replay", before, after, [], 6);
  await flushMoves(status);
  expect(status).toHaveBeenLastCalledWith("기보 전송 대기");
  expect(Object.keys(items)).toHaveLength(1);
  await flushMoves(status);
  expect(Object.keys(items)).toHaveLength(0);
  expect(send.mock.calls[0][1].body).toBe(send.mock.calls[1][1].body);
  expect(send.mock.calls[1][0]).toBe(`/api/${updates}/move`);
  expect(JSON.parse(send.mock.calls[1][1].body)).toMatchObject({
    updates, actions: [6], before, player: before.round.toMove, card: currentHandSorted(before.round)[0],
    drawn: deckOrders[0][16], placeType: 1, drawSource: 0, done: false,
  });
  expect(status).toHaveBeenLastCalledWith("기보 저장됨");
});

it("hides the opponent's private cards and deck order from search", () => {
  const { deckOrders, coinFlips } = matchFromSeed("privacy");
  const before = matchFromOrders(deckOrders, coinFlips, 3);
  const other = structuredClone(before);
  const r = other.round;
  const hidden = currentHandSorted(r, r.toMove === 0 ? 1 : 0)[0];
  const stock = r.deckOrder[r.drawPtr];
  r.cardLoc[stock] = r.cardLoc[hidden];
  r.cardLoc[hidden] = 0;
  r.deckOrder[r.drawPtr] = hidden;
  expect(searchView(before)).toEqual(searchView(other));
  expect(searchView(before).loc.filter(v => v === 0)).toHaveLength(52);
  r.handPublic[stock] = true;
  expect(searchView(other).loc[stock]).toBe(2);
});
