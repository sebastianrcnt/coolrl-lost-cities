import * as ort from "onnxruntime-web/all";
import { matchLegalActionMask, type MatchState } from "../game/match";
import { matchObservation } from "../game/matchObservation";

import { sampleLegal, turnDraw } from "./sample";

// One WASM module serves every session, so runs must not overlap.
let last: Promise<unknown> = Promise.resolve();
export function run(session: ort.InferenceSession, obs: Float32Array, rows = 1) {
  const feeds = { obs: new ort.Tensor("float32", obs, [rows, obs.length / rows]) };
  const next = last.then(() => session.run(feeds));
  last = next.catch(() => undefined);
  return next;
}

export class Policy {
  constructor(private readonly session: ort.InferenceSession) {}

  async action(match: MatchState, seed: string): Promise<number> {
    const obs = matchObservation(match, match.round.toMove);
    const result = await run(this.session, obs);
    const logits = result.logits?.data;
    const legal = matchLegalActionMask(match);
    if (!logits || logits.length !== legal.length) throw new Error("Unexpected policy output");
    return sampleLegal(logits, legal, turnDraw(seed, match.roundIdx, match.round.stepCount));
  }
}

async function initializePolicy(url: string): Promise<Policy> {
  const create = async (provider: "webgpu" | "wasm") =>
    new Policy(await ort.InferenceSession.create(url, {
      executionProviders: [provider],
      graphOptimizationLevel: "all",
    }));
  if ("gpu" in navigator) {
    try {
      return await create("webgpu");
    } catch (error) {
      console.warn("WebGPU initialization failed, trying WASM", error);
    }
  }
  return create("wasm");
}

const analysts = new Map<string, Promise<ort.InferenceSession>>();

/** Session for hints and reviews. The CPU is fast enough and works without HTTPS. */
export function loadAnalyst(url: string): Promise<ort.InferenceSession> {
  let session = analysts.get(url);
  if (!session) {
    session = ort.InferenceSession.create(url, { executionProviders: ["wasm"] });
    session.catch(() => analysts.delete(url));
    analysts.set(url, session);
  }
  return session;
}

const sessions = new Map<string, Promise<Policy>>();

export function loadPolicy(url: string): Promise<Policy> {
  const existing = sessions.get(url);
  if (existing) return existing;
  const session = initializePolicy(url);
  sessions.set(url, session);
  return session;
}
