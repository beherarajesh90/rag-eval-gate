/**
 * One shared view of the backend's health, so the sidebar and the pages never disagree.
 *
 * The free backend sleeps when idle: this asks until it answers and its model has loaded,
 * then stops. It never keeps polling, which would hold the instance awake.
 */
import { fetchHealth, isConfigured } from "./api";

export type HealthBody = { status: string; chunks: number; retrieval?: string; dense?: string };
export type Health = {
  phase: "checking" | "waking" | "ready" | "unreachable" | "unconfigured";
  retrieval?: string;
  dense?: string;
  passages?: number;
};
export type Tone = "good" | "warn" | "bad" | "idle";

export const CHECKING: Health = { phase: "checking" };
const INTERVAL_MS = 5000;
const LIMIT = 36; // about three minutes

type Options = {
  fetch: () => Promise<HealthBody | null>;
  sleep?: (ms: number) => Promise<unknown>;
  limit?: number;
  configured?: boolean;
};

export function createHealth({ fetch, sleep = (ms) => new Promise((r) => setTimeout(r, ms)), limit = LIMIT, configured = true }: Options) {
  let state: Health = configured ? CHECKING : { phase: "unconfigured" };
  let polling: Promise<void> | null = null;
  let running = true;
  const listeners = new Set<() => void>();
  const set = (next: Health) => {
    state = next;
    listeners.forEach((listener) => listener());
  };

  const run = () =>
    (polling ??= poll().finally(() => {
      running = false;
    }));

  async function poll() {
    for (let attempt = 0; attempt < limit; attempt++) {
      if (attempt) await sleep(INTERVAL_MS);
      const body = await fetch();
      if (body) {
        set({ phase: "ready", retrieval: body.retrieval, dense: body.dense, passages: body.chunks });
        if (body.dense !== "loading") return;
      } else if (state.phase !== "ready") {
        set({ phase: "waking" });
      }
    }
    if (state.phase !== "ready") set({ phase: "unreachable" });
  }

  return {
    getState: () => state,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
    start: (): Promise<void> => (configured ? run() : Promise.resolve()),
    /** Ask again, after a failure showed the last report may be out of date. */
    recheck(): Promise<void> {
      if (!configured) return Promise.resolve();
      if (!running) {
        polling = null;
        running = true;
        set(CHECKING);
      }
      return run();
    },
    /** A streamed answer proves the server is awake, whatever the last poll said. */
    confirm() {
      if (state.phase !== "ready") set({ ...state, phase: "ready" });
    },
  };
}

export function describeHealth({ phase, retrieval, dense }: Health): { label: string; tone: Tone; detail: string } {
  if (phase === "checking") return { label: "Checking", tone: "idle", detail: "Contacting the server" };
  if (phase === "waking") return { label: "Waking up", tone: "warn", detail: "A free server sleeps when idle; about a minute" };
  if (phase === "unreachable") return { label: "Unreachable", tone: "bad", detail: "No answer from the server" };
  if (phase === "unconfigured") return { label: "Not connected", tone: "bad", detail: "No server address in this build" };
  if (dense === "loading") return { label: "Starting", tone: "warn", detail: "Keyword search while the model loads" };
  if (retrieval === "bm25") return { label: "Degraded", tone: "warn", detail: "Keyword search only" };
  const name = retrieval === "dense" ? "Dense" : retrieval === "hybrid" ? "Hybrid" : "Keyword";
  return { label: "Operational", tone: "good", detail: `${name} ${name === "Keyword" ? "search" : "retrieval"}` };
}

let shared: ReturnType<typeof createHealth> | undefined;

export function getHealth() {
  return (shared ??= createHealth({ fetch: () => fetchHealth(), configured: isConfigured() }));
}
