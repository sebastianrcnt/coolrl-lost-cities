import { expect, it } from "vitest";
import { caseReport } from "./caseReport";
import { replay } from "./timeline";

const game = { seed: "123456", mode: 3 as const, game: "test", time: "", done: false };

it("replays the red four decision without later actions unless requested", () => {
  const frames = replay({ ...game, actions: [12, 12, 24] });
  const text = caseReport(frames, 2, false);
  expect(text).toContain("나 손패 · 빨강4 파랑10 초록4 초록5 초록6 초록10 노랑4 노랑10");
  expect(text).toContain("남은 덱 42장 (다음 장부터) · 초록투자");
  expect(text).toContain("2수 상대 · 파랑3 원정");
  expect(text).not.toContain("3수 나");
  expect(text).toContain("-40 / -17");
  const full = caseReport(frames, 2, true);
  expect(full).toContain("★ 선택 국면\n3수 나 · 초록4 원정 → 덱에서 초록투자");
  expect(full).toContain("-32 / -17");
});

it("includes later rounds only for full records and leaves the game unchanged", () => {
  const frames = replay({ ...game, actions: Array(46).fill(6) });
  const before = JSON.stringify(frames);
  expect(caseReport(frames, 44, false)).not.toContain("[2R 시작]");
  expect(caseReport(frames, 44, true)).toContain("[2R 시작]");
  expect(JSON.stringify(frames)).toBe(before);
});
