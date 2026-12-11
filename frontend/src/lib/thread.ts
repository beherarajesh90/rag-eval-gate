/**
 * One conversation, kept only in the browser. Each question is answered on its own:
 * earlier turns are never sent to the server.
 */
import { INTERRUPTED_MESSAGE, UNAVAILABLE_MESSAGE, UNREACHABLE_MESSAGE, type Rating } from "./api";
import type { Preset } from "./presets";
import type { Citation, QueryEvent } from "./sse";
import type { AskStatus } from "./wake";

export type AnswerDetails = {
  request_id: string;
  model: string | null;
  retrieval: string;
  passages: number;
  retrieval_ms: number | null;
  first_token_ms: number | null;
  total_ms: number | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
};

export type Turn = {
  id: string;
  question: string;
  /** Asked with staff access, so the answer may quote restricted documents. */
  staff: boolean;
  /** Name of the attached document that was searched, or "" for the documentation. */
  source: string;
  status: AskStatus;
  answer: string;
  citations: Citation[];
  cited: number[] | null;
  error: string;
  answerId?: string;
  details?: AnswerDetails;
  saved?: string;
  rated: Rating | "sending" | "failed" | null;
};

export function newTurn(id: string, question: string, staff: boolean, source = ""): Turn {
  return { id, question, staff, source, status: "waiting", answer: "", citations: [], cited: null, error: "", rated: null };
}

/** An example question's committed answer: nothing was measured, so it carries no details. */
export function savedTurn(id: string, question: string, preset: Preset, note: string): Turn {
  const { citations, answer, cited } = preset;
  return { ...newTurn(id, question, false), status: "done", answer, citations, cited, saved: note };
}

export function applyEvent(turn: Turn, event: QueryEvent): Turn {
  switch (event.type) {
    case "citations":
      return { ...turn, status: "streaming", citations: event.items };
    case "token":
      return { ...turn, answer: turn.answer + event.text };
    case "cited":
      return { ...turn, cited: event.ns };
    case "done":
      return { ...turn, status: "done", answerId: event.answer_id, details: event.details };
    case "error":
      return { ...turn, status: "error", error: event.message };
  }
}

export function sourceGroups({ citations, cited }: Turn): { title: string; items: Citation[]; used: boolean }[] {
  if (!citations.length) return [];
  if (cited === null) return [{ title: "Retrieved passages", items: citations, used: false }];
  const used = new Set(cited);
  return [
    { title: "Cited sources", items: citations.filter((c) => used.has(c.n)), used: true },
    { title: "Also retrieved", items: citations.filter((c) => !used.has(c.n)), used: false },
  ].filter((group) => group.items.length);
}

const count = (n: number) => n.toLocaleString("en-US");
const duration = (ms: number) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

export function detailRows(d: AnswerDetails): [string, string][] {
  const rows: ([string, string] | false)[] = [
    d.model !== null && ["Model", d.model.split("/").pop()!],
    ["Retrieval", `${d.retrieval === "whole" ? "whole document" : d.retrieval}, ${count(d.passages)} ${d.passages === 1 ? "passage" : "passages"}`],
    d.first_token_ms !== null && ["First words", duration(d.first_token_ms)],
    d.total_ms !== null && ["Total", duration(d.total_ms)],
    d.prompt_tokens !== null &&
      d.completion_tokens !== null && ["Tokens", `${count(d.prompt_tokens)} in, ${count(d.completion_tokens)} out`],
    ["Request", d.request_id],
  ];
  return rows.filter((row): row is [string, string] => Array.isArray(row));
}

/** After sign-out, nothing a signed-in member was shown stays on screen. */
export function dropRestricted(turns: Turn[]): Turn[] {
  return turns.filter((turn) => !turn.staff || (!turn.answer && !turn.citations.length));
}

/** Failures that mean the server may be down, so its status is worth asking for again. */
export function isOutage(message: string): boolean {
  return message === UNREACHABLE_MESSAGE || message === UNAVAILABLE_MESSAGE || message === INTERRUPTED_MESSAGE;
}
