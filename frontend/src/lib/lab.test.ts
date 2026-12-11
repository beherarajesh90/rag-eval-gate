import { afterEach, describe, expect, it, vi } from "vitest";
import {
  EXPIRED_MESSAGE,
  LAB_RATE_LIMITED_MESSAGE,
  MAX_UPLOAD_BYTES,
  fetchChunks,
  ingestUrl,
  searchDocument,
  uploadDocument,
} from "./lab";
import { NOT_CONFIGURED_MESSAGE, UNREACHABLE_MESSAGE } from "./api";

const API = "https://api.example";
const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

afterEach(() => vi.unstubAllGlobals());

describe("uploadDocument", () => {
  it("posts the file as multipart field `file` without setting Content-Type", async () => {
    const fetchMock = vi.fn().mockResolvedValue(json(201, { id: "abc", loader: "markdown" }));
    vi.stubGlobal("fetch", fetchMock);
    const r = await uploadDocument(new File(["# Hi"], "a.md"), { apiUrl: API });
    expect(r).toEqual({ ok: true, data: { id: "abc", loader: "markdown" } });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API}/lab/documents`);
    expect(init.method).toBe("POST");
    expect(init.headers).toBeUndefined(); // the browser adds the multipart boundary
    expect((init.body as FormData).get("file")).toBeInstanceOf(File);
  });

  it("refuses a file over the limit without calling the server", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const big = new File([new Uint8Array(MAX_UPLOAD_BYTES + 1)], "big.pdf");
    const r = await uploadDocument(big, { apiUrl: API });
    expect(r.ok).toBe(false);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows the server's reason for 413, 415 and 422", async () => {
    for (const status of [413, 415, 422]) {
      vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(status, { detail: `reason ${status}` })));
      expect(await uploadDocument(new File(["x"], "a.md"), { apiUrl: API })).toEqual({
        ok: false,
        error: `reason ${status}`,
      });
    }
  });

  it("maps rate limits, network failures and a missing backend URL", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(429, { error: "rate_limited" })));
    expect(await uploadDocument(new File(["x"], "a.md"), { apiUrl: API })).toEqual({
      ok: false,
      error: LAB_RATE_LIMITED_MESSAGE,
    });
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("network")));
    expect(await uploadDocument(new File(["x"], "a.md"), { apiUrl: API })).toEqual({
      ok: false,
      error: UNREACHABLE_MESSAGE,
    });
    expect(await uploadDocument(new File(["x"], "a.md"), { apiUrl: "" })).toEqual({
      ok: false,
      error: NOT_CONFIGURED_MESSAGE,
    });
  });
});

describe("fetchChunks and searchDocument", () => {
  const params = { strategy: "fixed" as const, size: 128, overlap: 16 };

  it("posts the parameters as JSON", async () => {
    const fetchMock = vi.fn().mockResolvedValue(json(200, { stats: {}, chunks: [] }));
    vi.stubGlobal("fetch", fetchMock);
    await fetchChunks("abc", params, { apiUrl: API });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API}/lab/documents/abc/chunks`);
    expect(JSON.parse(init.body)).toEqual(params);
    expect(init.headers).toEqual({ "Content-Type": "application/json" });
  });

  it("marks an expired session so the page can ask for the file again", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(404, { detail: "gone" })));
    expect(await searchDocument("abc", { ...params, question: "q", k: 5 }, { apiUrl: API })).toEqual({
      ok: false,
      error: EXPIRED_MESSAGE,
      expired: true,
    });
  });

  it("escapes the session id in the path", async () => {
    const fetchMock = vi.fn().mockResolvedValue(json(200, { hits: [] }));
    vi.stubGlobal("fetch", fetchMock);
    await searchDocument("a/b", { ...params, question: "q", k: 5 }, { apiUrl: API });
    expect(fetchMock.mock.calls[0][0]).toBe(`${API}/lab/documents/a%2Fb/search`);
  });
});

describe("ingestUrl", () => {
  it("posts the trimmed link as JSON", async () => {
    const fetchMock = vi.fn().mockResolvedValue(json(201, { id: "abc", loader: "html" }));
    vi.stubGlobal("fetch", fetchMock);
    const r = await ingestUrl("  https://docs.example/page  ", { apiUrl: API });
    expect(r).toEqual({ ok: true, data: { id: "abc", loader: "html" } });
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe(`${API}/lab/documents/url`);
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ url: "https://docs.example/page" });
  });

  it("shows the server's reason when a link is refused", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json(422, { detail: "It must be a public web page." })));
    expect(await ingestUrl("http://10.0.0.1/", { apiUrl: API })).toEqual({
      ok: false,
      error: "It must be a public web page.",
    });
  });
});
