import { afterEach, describe, expect, it, vi } from "vitest";
import {
  INTERRUPTED_MESSAGE,
  SIGNED_OUT_MESSAGE,
  NOT_CONFIGURED_MESSAGE,
  isConfigured,
  QUOTA_MESSAGE,
  RATE_LIMITED_MESSAGE,
  UNAVAILABLE_MESSAGE,
  UNREACHABLE_MESSAGE,
  fetchHealth,
  DOCUMENT_GONE_MESSAGE,
  sendFeedback,
  streamQuery,
} from "./api";
import type { QueryEvent } from "./sse";

const API = "https://space.example/";

function sseResponse(frames: string[]): Response {
  const enc = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const f of frames) controller.enqueue(enc.encode(f));
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

async function collect(question = "How?"): Promise<QueryEvent[]> {
  const events: QueryEvent[] = [];
  await streamQuery(question, (e) => events.push(e), { apiUrl: API });
  return events;
}

afterEach(() => vi.unstubAllGlobals());

describe("streamQuery", () => {
  it("posts the question and emits events split across network chunks", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      sseResponse(['data: {"type":"token","te', 'xt":"Hi"}\n\ndata: {"type":"done"}\n\n']),
    );
    vi.stubGlobal("fetch", fetchMock);
    expect(await collect()).toEqual([{ type: "token", text: "Hi" }, { type: "done" }]);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("https://space.example/query");
    expect(JSON.parse(init.body)).toEqual({ question: "How?" });
  });

  it("maps 429 quota_reached to a friendly error event", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ error: "quota_reached" }, { status: 429 })));
    expect(await collect()).toEqual([{ type: "error", message: QUOTA_MESSAGE }]);
  });

  it("maps 429 rate_limited to a wait-a-moment message, not the quota message", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ error: "rate_limited" }, { status: 429 })));
    expect(await collect()).toEqual([{ type: "error", message: RATE_LIMITED_MESSAGE }]);
    expect(RATE_LIMITED_MESSAGE).toMatch(/minute/); // matches Retry-After: 60
  });

  it("maps network failure to an error event", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    expect(await collect()).toEqual([{ type: "error", message: UNREACHABLE_MESSAGE }]);
  });

  it("treats a 503 HTML page (sleeping backend) as unavailable, never parsing it", async () => {
    const html = new Response("<html>Building...</html>", { status: 503, headers: { "content-type": "text/html" } });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(html));
    expect(await collect()).toEqual([{ type: "error", message: UNAVAILABLE_MESSAGE }]);
  });

  it("treats a 200 response that is not an event stream as unavailable", async () => {
    const html = new Response("<html>ok</html>", { status: 200, headers: { "content-type": "text/html" } });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(html));
    expect(await collect()).toEqual([{ type: "error", message: UNAVAILABLE_MESSAGE }]);
  });

  it("reports an interrupted stream that ends without done or error", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(sseResponse(['data: {"type":"token","text":"a"}\n\n'])));
    expect(await collect()).toEqual([
      { type: "token", text: "a" },
      { type: "error", message: INTERRUPTED_MESSAGE },
    ]);
  });

  it("reports a config error without fetching when no API URL is configured", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubEnv("NEXT_PUBLIC_API_URL", "");
    const events: QueryEvent[] = [];
    await streamQuery("How?", (e) => events.push(e), { apiUrl: "" });
    expect(events).toEqual([{ type: "error", message: NOT_CONFIGURED_MESSAGE }]);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(isConfigured("")).toBe(false);
    expect(isConfigured(API)).toBe(true);
    vi.unstubAllEnvs();
  });

  it("never calls the API for blank or oversize questions", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    expect(await collect("   ")).toEqual([]);
    expect(await collect("x".repeat(501))).toEqual([]);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("fetchHealth", () => {
  it("returns the report only for a JSON ok response", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ status: "ok", chunks: 3, retrieval: "dense" })));
    expect(await fetchHealth(API)).toMatchObject({ chunks: 3, retrieval: "dense" });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("<html/>", { status: 503 })));
    expect(await fetchHealth(API)).toBeNull();
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("down")));
    expect(await fetchHealth(API)).toBeNull();
  });
});

describe("sendFeedback", () => {
  it("posts only the answer id and rating, and reports success on 204", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetchMock);
    expect(await sendFeedback("id-1", "down", { apiUrl: API })).toBe("ok");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("https://space.example/feedback");
    expect(JSON.parse(init.body)).toEqual({ answer_id: "id-1", rating: "down" });
  });

  it("maps an expired answer (404) and every other failure to failed, never throwing", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{}", { status: 404 })));
    expect(await sendFeedback("id-1", "up", { apiUrl: API })).toBe("failed");
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("network")));
    expect(await sendFeedback("id-1", "up", { apiUrl: API })).toBe("failed");
  });
});

describe("a signed-in question", () => {
  it("sends the token, and only when there is one", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => sseResponse(['data: {"type":"done"}\n\n']));
    vi.stubGlobal("fetch", fetchMock);
    await streamQuery("How?", () => {}, { apiUrl: API, token: "tok" });
    await streamQuery("How?", () => {}, { apiUrl: API, token: null });
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe("Bearer tok");
    expect(fetchMock.mock.calls[1][1].headers).not.toHaveProperty("Authorization");
  });

  it("reports a refused token instead of answering as public without saying so", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ detail: "no" }, { status: 401 })));
    const events: QueryEvent[] = [];
    const onUnauthorized = vi.fn();
    await streamQuery("How?", (e) => events.push(e), { apiUrl: API, token: "tok", onUnauthorized });
    expect(events).toEqual([{ type: "error", message: SIGNED_OUT_MESSAGE }]);
    expect(onUnauthorized).toHaveBeenCalled();
  });
});

describe("streamQuery with an attached document", () => {
  it("sends the session id in the body, never in the address", async () => {
    const fetch = vi.fn().mockResolvedValue(new Response("", { status: 429 }));
    vi.stubGlobal("fetch", fetch);
    await streamQuery("q", () => {}, { apiUrl: API, document: "secret-id" });
    await streamQuery("q", () => {}, { apiUrl: API });
    const [[url, init], [, plain]] = fetch.mock.calls;
    expect(url).toBe("https://space.example/query");
    expect(JSON.parse(init.body)).toEqual({ question: "q", document: "secret-id" });
    expect(JSON.parse(plain.body)).toEqual({ question: "q" });
  });

  it("says to attach again when the server has forgotten the document", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ detail: "gone" }, { status: 404 })));
    const events: unknown[] = [];
    const onGone = vi.fn();
    await streamQuery("q", (e) => events.push(e), { apiUrl: API, document: "id", onGone });
    expect(onGone).toHaveBeenCalledTimes(1);
    expect(events).toEqual([{ type: "error", message: DOCUMENT_GONE_MESSAGE }]);
  });
});
