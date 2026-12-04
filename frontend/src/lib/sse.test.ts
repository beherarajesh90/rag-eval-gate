import { describe, expect, it } from "vitest";
import { parseSSE } from "./sse";

describe("parseSSE", () => {
  it("returns complete events and keeps partial remainder", () => {
    const { events, rest } = parseSSE('data: {"type":"token","text":"a"}\n\ndata: {"type":"to');
    expect(events).toEqual([{ type: "token", text: "a" }]);
    expect(rest).toBe('data: {"type":"to');
  });

  it("handles two events in one chunk", () => {
    const { events, rest } = parseSSE('data: {"type":"done"}\n\ndata: {"type":"cited","ns":[1]}\n\n');
    expect(events).toEqual([{ type: "done" }, { type: "cited", ns: [1] }]);
    expect(rest).toBe("");
  });

  it("ignores malformed JSON frame without throwing", () => {
    const { events } = parseSSE('data: {not json}\n\ndata: {"type":"done"}\n\n');
    expect(events).toEqual([{ type: "done" }]);
  });

  it("accepts CRLF frame separators", () => {
    const { events } = parseSSE('data: {"type":"done"}\r\n\r\n');
    expect(events).toEqual([{ type: "done" }]);
  });

  it("ignores frames whose type is unknown", () => {
    const { events } = parseSSE('data: {"type":"weird"}\n\n');
    expect(events).toEqual([]);
  });
});

describe("done event", () => {
  it("keeps the answer id the server attaches", () => {
    const { events } = parseSSE('data: {"type":"done","answer_id":"abc"}\n\n');
    expect(events).toEqual([{ type: "done", answer_id: "abc" }]);
  });
});
