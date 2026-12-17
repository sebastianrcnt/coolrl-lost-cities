import * as ort from "onnxruntime-web/all";
import { matchLegalActionMask, type MatchState } from "../game/match";
import { matchObservation } from "../game/matchObservation";

import { sampleLegal, turnDraw } from "./sample";

type Model = "borealis" | "ppo2000";

export class Policy {
  constructor(private readonly session: ort.InferenceSession) {}

  async action(match: MatchState, seed: string): Promise<number> {
    const obs = matchObservation(match, match.round.toMove);
    const result = await this.session.run({ obs: new ort.Tensor("float32", obs, [1, obs.length]) });
    const logits = result.logits?.data;
    const legal = matchLegalActionMask(match);
    if (!logits || logits.length !== legal.length) throw new Error("Unexpected policy output");
    return sampleLegal(logits, legal, turnDraw(seed, match.roundIdx, match.round.stepCount));
  }
}

async function initializePolicy(model: Model): Promise<Policy> {
  const url = `${import.meta.env.BASE_URL}models/${model}.onnx`;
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

const sessions: Partial<Record<Model, Promise<Policy>>> = {};

export function loadPolicy(model: Model): Promise<Policy> {
  return sessions[model] ??= initializePolicy(model);
}
