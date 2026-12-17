import * as ort from "onnxruntime-web/all";
import { matchLegalActionMask, type MatchState } from "../game/match";
import { matchObservation } from "../game/matchObservation";

const MODEL_URL = `${import.meta.env.BASE_URL}models/borealis.onnx`;

export class Policy {
  constructor(private readonly session: ort.InferenceSession) {}

  async action(match: MatchState): Promise<number> {
    const obs = matchObservation(match, match.round.toMove);
    const result = await this.session.run({ obs: new ort.Tensor("float32", obs, [1, obs.length]) });
    const logits = result.logits?.data;
    const legal = matchLegalActionMask(match);
    if (!logits || logits.length !== legal.length) throw new Error("Unexpected policy output");
    let best = -1;
    let score = -Infinity;
    for (let action = 0; action < legal.length; action++) {
      const value = Number(logits[action]);
      if (legal[action] && value > score) {
        best = action;
        score = value;
      }
    }
    if (best === -1) throw new Error("No legal action with a valid score");
    return best;
  }
}

async function initializePolicy(): Promise<Policy> {
  const create = async (provider: "webgpu" | "wasm") =>
    new Policy(await ort.InferenceSession.create(MODEL_URL, {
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

let policyPromise: Promise<Policy> | undefined;

export function loadPolicy(): Promise<Policy> {
  return policyPromise ??= initializePolicy();
}
