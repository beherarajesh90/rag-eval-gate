import { describe, expect, it } from "vitest";
import { INTERRUPTED_MESSAGE, QUOTA_MESSAGE, UNAVAILABLE_MESSAGE, UNREACHABLE_MESSAGE } from "./api";
import { applyEvent, detailRows, dropRestricted, isOutage, newTurn, savedTurn, sourceGroups, type AnswerDetails } from "./thread";

const cite = (n: number) => ({ n, source: "docs/en/docs/tutorial/cors.md", anchor: "a", snippet: "s", url: "https://x" });
const details: AnswerDetails = {
  request_id: "abc123",
  model: "openai/gpt-oss-120b",
  retrieval: "dense",
  passages: 4,
  retrieval_ms: 80,
  first_token_ms: 640,
  total_ms: 1574,
  prompt_tokens: 1252,
  completion_tokens: 176,
};

describe("applyEvent", () => {
  it("builds one answer from the stream", () => {
    let turn = newTurn("t1", "How?", false);
    expect(turn.status).toBe("waiting");
    turn = applyEvent(turn, { type: "citations", items: [cite(1), cite(2)] });
    expect(turn.status).toBe("streaming");
    turn = applyEvent(turn, { type: "token", text: "Use " });
    turn = applyEvent(turn, { type: "token", text: "it [2]." });
    turn = applyEvent(turn, { type: "cited", ns: [2] });
    turn = applyEvent(turn, { type: "done", answer_id: "id-1", details });
    expect(turn).toMatchObject({ status: "done", answer: "Use it [2].", answerId: "id-1", details });
  });

  it("keeps what arrived when the stream fails", () => {
    const turn = applyEvent(applyEvent(newTurn("t1", "How?", false), { type: "token", text: "Half" }), {
      type: "error",
      message: QUOTA_MESSAGE,
    });
    expect(turn).toMatchObject({ status: "error", answer: "Half", error: QUOTA_MESSAGE });
  });
});

describe("sourceGroups", () => {
  it("puts cited sources first once the answer says which it used", () => {
    const turn = { ...newTurn("t1", "q", false), citations: [cite(1), cite(2)] };
    expect(sourceGroups(turn).map((g) => g.title)).toEqual(["Retrieved passages"]);
    const done = sourceGroups({ ...turn, cited: [2] });
    expect(done.map((g) => [g.title, g.items.map((c) => c.n)])).toEqual([
      ["Cited sources", [2]],
      ["Also retrieved", [1]],
    ]);
  });
});

describe("savedTurn", () => {
  it("is complete at once and claims no live measurements", () => {
    const turn = savedTurn("t1", "q", { question: "q", citations: [cite(1)], answer: "A [1]", cited: [1] }, "Saved answer");
    expect(turn).toMatchObject({ status: "done", answer: "A [1]", saved: "Saved answer" });
    expect(turn.details).toBeUndefined();
    expect(turn.answerId).toBeUndefined();
  });
});

describe("detailRows", () => {
  it("states each measurement in plain units", () => {
    expect(detailRows(details)).toEqual([
      ["Model", "gpt-oss-120b"],
      ["Retrieval", "dense, 4 passages"],
      ["First words", "640 ms"],
      ["Total", "1.6 s"],
      ["Tokens", "1,252 in, 176 out"],
      ["Request", "abc123"],
    ]);
  });

  it("leaves out what was not measured instead of showing zero", () => {
    const rows = detailRows({ ...details, model: null, passages: 0, first_token_ms: null, prompt_tokens: null });
    expect(rows.map((r) => r[0])).toEqual(["Retrieval", "Total", "Request"]);
  });
});

describe("dropRestricted", () => {
  it("removes answers given to a signed-in member once they are no longer one", () => {
    const turns = [
      newTurn("t1", "public", false),
      { ...newTurn("t2", "handbook", true), answer: "secret" },
      { ...newTurn("t3", "searched", true), citations: [cite(1)] },
    ];
    expect(dropRestricted(turns).map((t) => t.id)).toEqual(["t1"]);
  });

  it("keeps a refused question, so the reason for the sign-out stays visible", () => {
    const turns = [{ ...newTurn("t1", "q", true), status: "error" as const, error: "signed out" }];
    expect(dropRestricted(turns)).toEqual(turns);
  });
});

describe("isOutage", () => {
  it("is true only for failures that say something about the server", () => {
    expect([UNREACHABLE_MESSAGE, UNAVAILABLE_MESSAGE, INTERRUPTED_MESSAGE].map(isOutage)).toEqual([true, true, true]);
    expect(isOutage(QUOTA_MESSAGE)).toBe(false);
  });
});

describe("source of an answer", () => {
  it("remembers which document was searched", () => {
    expect(newTurn("t1", "q", false).source).toBe("");
    expect(newTurn("t2", "q", false, "handbook.md").source).toBe("handbook.md");
  });
});
