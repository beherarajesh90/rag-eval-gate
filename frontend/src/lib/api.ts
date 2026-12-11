import type { HealthBody } from "./health";
import { parseSSE, type QueryEvent } from "./sse";

export const MAX_QUESTION_CHARS = 500;

export const QUOTA_MESSAGE = "Demo quota reached for now. Try again later.";
export const RATE_LIMITED_MESSAGE = "You are asking quickly. Wait about a minute, then try again.";
export const UNREACHABLE_MESSAGE = "Could not reach the server. It may be waking up; try again in a moment.";
export const UNAVAILABLE_MESSAGE = "The server is starting up or unavailable. Try again in a minute.";
export const DOCUMENT_GONE_MESSAGE =
  "The server no longer holds that document (uploads are forgotten after an hour, or when it sleeps). Attach it again.";
export const INVALID_MESSAGE = `Please enter a question of 1 to ${MAX_QUESTION_CHARS} characters.`;
export const INTERRUPTED_MESSAGE = "The answer was interrupted. Please try again.";
export const SIGNED_OUT_MESSAGE =
  "Your sign-in was not accepted, so you are signed out. Sign in again, or ask again for a public answer.";
export const NOT_CONFIGURED_MESSAGE =
  "This site is not connected to its backend (NEXT_PUBLIC_API_URL is not set at build time).";

function baseUrl(apiUrl?: string): string {
  return (apiUrl ?? process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/+$/, "");
}

/** False when no backend URL was set at build time (NEXT_PUBLIC_* values are inlined by next build). */
export function isConfigured(apiUrl?: string): boolean {
  return baseUrl(apiUrl) !== "";
}

export function isValidQuestion(question: string): boolean {
  return question.trim().length > 0 && question.length <= MAX_QUESTION_CHARS;
}

/**
 * Stream an answer from the backend, calling `onEvent` for each event.
 * Every failure becomes a single `error` event; this function never throws
 * (an aborted request ends silently).
 */
export async function streamQuery(
  question: string,
  onEvent: (e: QueryEvent) => void,
  opts: {
    apiUrl?: string;
    signal?: AbortSignal;
    token?: string | null;
    onUnauthorized?: () => void;
    /** Session id of an attached document: search only that. */
    document?: string;
    onGone?: () => void;
  } = {},
): Promise<void> {
  if (!isValidQuestion(question)) return;
  if (!isConfigured(opts.apiUrl)) {
    onEvent({ type: "error", message: NOT_CONFIGURED_MESSAGE });
    return;
  }

  let response: Response;
  try {
    response = await fetch(`${baseUrl(opts.apiUrl)}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(opts.token ? { Authorization: `Bearer ${opts.token}` } : {}) },
      body: JSON.stringify({ question, document: opts.document }),
      signal: opts.signal,
    });
  } catch {
    if (opts.signal?.aborted) return;
    onEvent({ type: "error", message: UNREACHABLE_MESSAGE });
    return;
  }

  if (response.status === 401) {
    opts.onUnauthorized?.();
    onEvent({ type: "error", message: SIGNED_OUT_MESSAGE });
    return;
  }
  if (response.status === 404 && opts.document) {
    opts.onGone?.();
    onEvent({ type: "error", message: DOCUMENT_GONE_MESSAGE });
    return;
  }
  if (response.status === 429) {
    let kind = "";
    try {
      kind = (await response.json())?.error ?? "";
    } catch {
      // non-JSON 429 (platform proxy): treat as quota
    }
    onEvent({ type: "error", message: kind === "rate_limited" ? RATE_LIMITED_MESSAGE : QUOTA_MESSAGE });
    return;
  }
  if (response.status === 422) {
    onEvent({ type: "error", message: INVALID_MESSAGE });
    return;
  }
  const contentType = response.headers.get("content-type") ?? "";
  if (!response.ok || !contentType.startsWith("text/event-stream") || !response.body) {
    onEvent({ type: "error", message: UNAVAILABLE_MESSAGE });
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parsed = parseSSE(buffer);
      buffer = parsed.rest;
      for (const event of parsed.events) {
        if (event.type === "done" || event.type === "error") finished = true;
        onEvent(event);
      }
    }
  } catch {
    if (opts.signal?.aborted) return;
  }
  if (!finished && !opts.signal?.aborted) {
    onEvent({ type: "error", message: INTERRUPTED_MESSAGE });
  }
}

/** The backend's /health report, or null while it does not answer with status "ok". */
export async function fetchHealth(apiUrl?: string): Promise<HealthBody | null> {
  try {
    const response = await fetch(`${baseUrl(apiUrl)}/health`, { cache: "no-store" });
    if (!response.ok) return null;
    const body = await response.json();
    return body?.status === "ok" ? body : null;
  } catch {
    return null;
  }
}

export type Rating = "up" | "down";

/** Rate a finished answer by the id the server sent on `done`. Never throws. */
export async function sendFeedback(
  answerId: string,
  rating: Rating,
  opts: { apiUrl?: string } = {},
): Promise<"ok" | "failed"> {
  if (!isConfigured(opts.apiUrl)) return "failed";
  try {
    const response = await fetch(`${baseUrl(opts.apiUrl)}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ answer_id: answerId, rating }),
    });
    return response.ok ? "ok" : "failed";
  } catch {
    return "failed";
  }
}
