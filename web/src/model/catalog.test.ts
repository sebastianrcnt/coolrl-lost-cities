import { describe, expect, it } from "vitest";
import { opponentGroups, opponents, selectedOpponent } from "./catalog";

describe("opponent menu", () => {
  it("keeps all models addressable by stable, unique IDs", () => {
    const choices = Array.from(opponentGroups.values()).flat();
    expect(choices.length).toBe(opponents.size);
    for (const choice of choices) {
      expect(selectedOpponent(choice.id)).toBe(choice);
      if (!choice.id.startsWith("expert")) expect(choice.url).toMatch(/\.onnx$/);
    }
    expect(selectedOpponent(null).id).toBe("ppo");
    expect(selectedOpponent("../invalid").id).toBe("ppo");
  });

  it("separates the response policy from the pure self-play run", () => {
    expect(selectedOpponent("ppo3000").url).toMatch(/\/models\/ppo3000\.onnx$/);
    expect(selectedOpponent("ppo3000-expert3-1000").url).toMatch(/\/models\/ppo3000-expert3-1000\.onnx$/);
    expect(selectedOpponent("ppo2000").url).toMatch(/\/models\/ppo2000\.onnx$/);
    expect(selectedOpponent("expert4").name).toBe("Expert v4");
    expect(selectedOpponent("expert3").url).toBeUndefined();
  });
});
