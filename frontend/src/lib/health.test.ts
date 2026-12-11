import { describe, expect, it, vi } from "vitest";
import { createHealth, describeHealth, type HealthBody } from "./health";

const ok = (over: Partial<HealthBody> = {}): HealthBody => ({ status: "ok", chunks: 1193, retrieval: "dense", ...over });
const store = (replies: (HealthBody | null)[], limit = 10) => {
  const fetch = vi.fn(async () => (replies.length > 1 ? replies.shift()! : replies[0]));
  const health = createHealth({ fetch, sleep: async () => {}, limit });
  const phases: string[] = [];
  health.subscribe(() => phases.push(health.getState().phase));
  return { health, fetch, phases };
};

describe("createHealth", () => {
  it("stops asking once the server is fully up", async () => {
    const { health, fetch } = store([ok()]);
    await health.start();
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(health.getState()).toMatchObject({ phase: "ready", retrieval: "dense", passages: 1193 });
  });

  it("reports waking while the server sleeps, and keeps watching while the model loads", async () => {
    const { health, fetch, phases } = store([null, ok({ retrieval: "bm25", dense: "loading" }), ok()]);
    await health.start();
    expect(phases).toEqual(["waking", "ready", "ready"]);
    expect(fetch).toHaveBeenCalledTimes(3);
  });

  it("gives up after the limit", async () => {
    const { health, fetch } = store([null], 3);
    await health.start();
    expect(health.getState().phase).toBe("unreachable");
    expect(fetch).toHaveBeenCalledTimes(3);
  });

  it("polls once however many parts of the page ask", async () => {
    const { health, fetch } = store([ok()]);
    await Promise.all([health.start(), health.start()]);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("takes a streamed answer as proof the server is up", () => {
    const { health } = store([null]);
    health.confirm();
    expect(health.getState().phase).toBe("ready");
  });
});

describe("describeHealth", () => {
  const say = (state: Parameters<typeof describeHealth>[0]) => describeHealth(state);

  it("never relies on colour alone: every state has its own words", () => {
    expect(say({ phase: "ready", retrieval: "dense" })).toMatchObject({ label: "Operational", tone: "good" });
    expect(say({ phase: "ready", retrieval: "bm25", dense: "off" })).toMatchObject({ label: "Degraded", tone: "warn", detail: "Keyword search only" });
    expect(say({ phase: "ready", retrieval: "bm25", dense: "loading" })).toMatchObject({ label: "Starting", tone: "warn" });
    expect(say({ phase: "waking" })).toMatchObject({ label: "Waking up", tone: "warn" });
    expect(say({ phase: "unreachable" })).toMatchObject({ label: "Unreachable", tone: "bad" });
    expect(say({ phase: "checking" })).toMatchObject({ label: "Checking", tone: "idle" });
    expect(say({ phase: "unconfigured" })).toMatchObject({ label: "Not connected", tone: "bad" });
  });
});

describe("recheck", () => {
  it("asks again after a failed question, and not otherwise", async () => {
    const { health, fetch } = store([ok(), null], 2);
    await health.start();
    await health.start();
    expect(fetch).toHaveBeenCalledTimes(1);
    await health.recheck();
    expect(health.getState().phase).toBe("unreachable");
    expect(fetch).toHaveBeenCalledTimes(3);
  });

  it("joins a check that is already running", async () => {
    const { health, fetch } = store([ok()]);
    await Promise.all([health.start(), health.recheck()]);
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
