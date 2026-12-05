import { describe, expect, it } from "vitest";
import data from "../data/preset-answers.json";
import { EXAMPLES, findPreset, presetNote } from "./presets";

describe("findPreset", () => {
  it("finds every example question's saved answer", () => {
    expect(EXAMPLES).toEqual(data.answers.map((a) => a.question));
    for (const q of EXAMPLES) expect(findPreset(q)?.question).toBe(q);
  });

  it("ignores case and spacing, as when a visitor retypes an example", () => {
    expect(findPreset("  how do I enable   CORS? ")?.question).toBe("How do I enable CORS?");
  });

  it("returns null for any other question, which goes to the live backend", () => {
    expect(findPreset("How do I enable CORS in Django?")).toBeNull();
    expect(findPreset("")).toBeNull();
  });

  it("keeps the raw answer and cited numbers so the page renders it like a live one", () => {
    const p = findPreset(EXAMPLES[0])!;
    expect(p.answer.length).toBeGreaterThan(0);
    expect(p.cited.every((n: number) => p.citations.some((c) => c.n === n))).toBe(true);
  });
});

describe("presetNote", () => {
  it("says the answer is saved, when, and how it was made", () => {
    const note = presetNote();
    expect(note).toContain(data.meta.generated_at);
    expect(note).toContain("gpt-oss-120b");
    expect(note).toMatch(/saved answer/i);
  });
});
