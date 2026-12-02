import { describe, expect, it } from "vitest";
import { normalizeCitations } from "./cite";

describe("normalizeCitations", () => {
  it("rewrites fullwidth markers, with or without a line range, to [n]", () => {
    expect(normalizeCitations("sent【1】. runs【2†L3-L5】")).toBe("sent[1]. runs[2]");
  });

  it("keeps ASCII citations and code brackets unchanged", () => {
    expect(normalizeCitations('see [1]; allow_origins=["*"]')).toBe('see [1]; allow_origins=["*"]');
  });

  it("leaves an unfinished marker alone until the rest streams in", () => {
    expect(normalizeCitations("sent【1")).toBe("sent【1");
  });
});
