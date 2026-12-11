import type { AnswerDetails } from "./thread";

export type Citation = {
  n: number;
  source: string;
  anchor: string;
  snippet: string;
  url: string;
};

export type QueryEvent =
  | { type: "citations"; items: Citation[] }
  | { type: "token"; text: string }
  | { type: "cited"; ns: number[] }
  | { type: "done"; answer_id?: string; details?: AnswerDetails }
  | { type: "error"; message: string };

const KNOWN_TYPES = new Set(["citations", "token", "cited", "done", "error"]);

/**
 * Parse complete Server-Sent Event frames from `buffer`.
 * Returns parsed events and the unparsed remainder (a frame split across network chunks).
 * Malformed or unknown frames are skipped.
 */
export function parseSSE(buffer: string): { events: QueryEvent[]; rest: string } {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const frames = normalized.split("\n\n");
  const rest = frames.pop() ?? "";
  const events: QueryEvent[] = [];
  for (const frame of frames) {
    const data = frame
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).replace(/^ /, ""))
      .join("\n");
    if (!data) continue;
    try {
      const parsed = JSON.parse(data);
      if (parsed && typeof parsed === "object" && KNOWN_TYPES.has(parsed.type)) {
        events.push(parsed as QueryEvent);
      }
    } catch {
      // skip malformed frame
    }
  }
  return { events, rest };
}
