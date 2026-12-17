import { hashSeed, mulberry32 } from "../game/random";

// Independent of deck generation. Replaying a turn uses the same uniform draw.
export function turnDraw(seed: string, round: number, turn: number): number {
  return mulberry32(hashSeed(`ppo/${round}/${turn}/${seed}`))();
}

export function sampleLegal(logits: ArrayLike<unknown>, legal: boolean[], draw: number): number {
  if (logits.length !== legal.length || !(draw >= 0 && draw < 1)) throw new Error("Invalid sample");
  let max = -Infinity;
  for (let i = 0; i < legal.length; i++) {
    if (legal[i]) max = Math.max(max, Number(logits[i]));
  }
  if (!Number.isFinite(max)) throw new Error("No valid policy distribution");
  const weights = legal.map((valid, i) => valid ? Math.exp(Number(logits[i]) - max) : 0);
  let remaining = draw * weights.reduce((sum, weight) => sum + weight, 0);
  let last = -1;
  for (let i = 0; i < weights.length; i++) {
    if (weights[i] === 0) continue;
    last = i;
    remaining -= weights[i];
    if (remaining < 0) return i;
  }
  return last; // Rounding at the upper boundary.
}
