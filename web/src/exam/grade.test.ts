import { describe, expect, it } from "vitest";

import { grade, subset, type Question } from "./grade";

const q = (set: number, answer: number, area = "score") => ({ set, answer, area }) as Question;

describe("grade", () => {
  it("counts a set only when every view is right", () => {
    const questions = [q(0, 1), q(1, 2), q(0, 3), q(1, 0)];
    expect(grade(questions, [1, 2, 3, 1])).toEqual({ items: 4, right: 3, sets: 2, setsRight: 1 });
  });

  it("counts open questions as wrong, also when option 0 is correct", () => {
    expect(grade([q(0, 0)], [null])).toEqual({ items: 1, right: 0, sets: 1, setsRight: 0 });
  });

  it("grades one area", () => {
    const questions = [q(0, 1), q(1, 2, "timing"), q(1, 0, "timing")];
    expect(subset(questions, [0, 2, 0], x => x.area === "timing"))
      .toEqual({ items: 2, right: 2, sets: 1, setsRight: 1 });
  });
});
