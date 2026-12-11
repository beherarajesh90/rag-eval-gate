/**
 * Client for the Ingestion Lab API (backend/lab.py): upload a document or give a link, chunk it, search it.
 * Every function resolves to a Result and never throws.
 */
import { NOT_CONFIGURED_MESSAGE, UNAVAILABLE_MESSAGE, UNREACHABLE_MESSAGE, isConfigured } from "./api";

export const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
export const MAX_URL_CHARS = 2048;
export const ACCEPT = ".md,.markdown,.pdf,.html,.htm";
export const TOO_BIG_MESSAGE = "Files up to 5 MB.";
export const LAB_RATE_LIMITED_MESSAGE = "Too many Lab requests for now. Wait about a minute, then try again.";
export const EXPIRED_MESSAGE =
  "This document is no longer in memory (the free server forgets uploads after an hour or when it sleeps). Upload it again.";

export type Strategy = "heading" | "fixed" | "recursive";
export type ChunkParams = { strategy: Strategy; size: number; overlap: number };
export type SearchParams = ChunkParams & { question: string; k: number };

export type LabSection = { heading_path: string[]; level: number; page: number | null; chars: number };
export type LabDocument = {
  id: string;
  loader: string;
  title: string;
  chars: number;
  text: string;
  sections: LabSection[];
  dropped: string[];
  warnings: string[];
};
export type ChunkStats = {
  count: number;
  tokens_min: number;
  tokens_median: number;
  tokens_max: number;
  coverage: number;
  overlap_ratio: number;
  cross_section: number;
  split_code_blocks: number | null;
  split_tables: number | null;
};
export type LabChunk = { n: number; heading: string; tokens: number; text: string };
export type Chunking = { stats: ChunkStats; chunks: LabChunk[] };
export type LabHit = { n: number; score: number; rank: number };
export type SearchResult = { method: string; hits: LabHit[] };

export type Result<T> = { ok: true; data: T } | { ok: false; error: string; expired?: boolean };
type Opts = { apiUrl?: string };

function baseUrl(apiUrl?: string): string {
  return (apiUrl ?? process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/+$/, "");
}

async function call<T>(path: string, init: RequestInit, opts: Opts): Promise<Result<T>> {
  if (!isConfigured(opts.apiUrl)) return { ok: false, error: NOT_CONFIGURED_MESSAGE };
  let response: Response;
  try {
    response = await fetch(`${baseUrl(opts.apiUrl)}${path}`, init);
  } catch {
    return { ok: false, error: UNREACHABLE_MESSAGE };
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    // non-JSON error page from a proxy
  }
  if (response.ok) return { ok: true, data: body as T };
  if (response.status === 404) return { ok: false, error: EXPIRED_MESSAGE, expired: true };
  if (response.status === 429) return { ok: false, error: LAB_RATE_LIMITED_MESSAGE };
  const detail = (body as { detail?: unknown } | null)?.detail;
  if ([413, 415, 422].includes(response.status) && typeof detail === "string") return { ok: false, error: detail };
  return { ok: false, error: UNAVAILABLE_MESSAGE };
}

export async function uploadDocument(file: File, opts: Opts = {}): Promise<Result<LabDocument>> {
  if (file.size > MAX_UPLOAD_BYTES) return { ok: false, error: TOO_BIG_MESSAGE };
  const form = new FormData();
  form.append("file", file);
  return call<LabDocument>("/lab/documents", { method: "POST", body: form }, opts);
}

function postJson(body: unknown): RequestInit {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export function ingestUrl(url: string, opts: Opts = {}): Promise<Result<LabDocument>> {
  return call<LabDocument>("/lab/documents/url", postJson({ url: url.trim() }), opts);
}

export function fetchChunks(id: string, params: ChunkParams, opts: Opts = {}): Promise<Result<Chunking>> {
  return call<Chunking>(`/lab/documents/${encodeURIComponent(id)}/chunks`, postJson(params), opts);
}

export function searchDocument(id: string, params: SearchParams, opts: Opts = {}): Promise<Result<SearchResult>> {
  return call<SearchResult>(`/lab/documents/${encodeURIComponent(id)}/search`, postJson(params), opts);
}
