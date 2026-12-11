"use client";

import Link from "next/link";
import { useState, type FormEvent } from "react";
import { attachment } from "@/lib/attachment";
import {
  ACCEPT,
  MAX_URL_CHARS,
  fetchChunks,
  ingestUrl,
  searchDocument,
  uploadDocument,
  type ChunkParams,
  type Chunking,
  type LabDocument,
  type LabHit,
  type Result,
  type Strategy,
} from "@/lib/lab";
import styles from "./lab.module.css";

const CARDS_STEP = 50;
const TEXT_PREVIEW_CHARS = 20_000;
const SECTIONS_SHOWN = 60;
const DEFAULT_PARAMS: ChunkParams = { strategy: "heading", size: 256, overlap: 0 };

export default function Lab() {
  const [file, setFile] = useState<File | null>(null);
  const [link, setLink] = useState("");
  const [doc, setDoc] = useState<LabDocument | null>(null);
  const [name, setName] = useState(""); // what the visitor sent: the file's name or the link
  const [params, setParams] = useState<ChunkParams>(DEFAULT_PARAMS);
  const [applied, setApplied] = useState<ChunkParams | null>(null);
  const [chunking, setChunking] = useState<Chunking | null>(null);
  const [shown, setShown] = useState(CARDS_STEP);
  const [question, setQuestion] = useState("");
  const [hits, setHits] = useState<LabHit[] | null>(null);
  const [busy, setBusy] = useState<"upload" | "chunk" | "search" | null>(null);
  const [error, setError] = useState("");

  function forget(message: string) {
    setDoc(null);
    setChunking(null);
    setApplied(null);
    setHits(null);
    setError(message);
  }

  function onUpload(e: FormEvent) {
    e.preventDefault();
    if (file) void load(() => uploadDocument(file), file.name);
  }

  function onLink(e: FormEvent) {
    e.preventDefault();
    if (link.trim()) void load(() => ingestUrl(link), link.trim());
  }

  async function load(send: () => Promise<Result<LabDocument>>, sent: string) {
    setBusy("upload");
    setError("");
    setHits(null);
    setChunking(null);
    setApplied(null);
    const r = await send();
    setBusy(null);
    if (!r.ok) return forget(r.error);
    setDoc(r.data);
    setName(sent);
    await applyChunking(r.data.id, params);
  }

  async function applyChunking(id: string, p: ChunkParams) {
    setBusy("chunk");
    setError("");
    const r = await fetchChunks(id, p);
    setBusy(null);
    if (!r.ok) return r.expired ? forget(r.error) : setError(r.error);
    setChunking(r.data);
    setApplied(p);
    setShown(CARDS_STEP);
    setHits(null);
  }

  async function onSearch(e: FormEvent) {
    e.preventDefault();
    if (!doc || !applied || !question.trim()) return;
    setBusy("search");
    setError("");
    const r = await searchDocument(doc.id, { ...applied, question, k: 5 });
    setBusy(null);
    if (!r.ok) return r.expired ? forget(r.error) : setError(r.error);
    setHits(r.data.hits);
  }

  const stats = chunking?.stats;
  const changed = applied !== null && JSON.stringify(applied) !== JSON.stringify(params);

  return (
    <main className={styles.main}>
      <header>
        <h1>Ingestion Lab</h1>
        <p className={styles.sub}>
          Upload a document or give a link, and see the three steps before any answer is written: how it is <b>loaded</b>, how each
          strategy <b>chunks</b> it, and which chunks a question <b>retrieves</b>. These steps call no language model; asking
          the Assistant about a document does.
        </p>
        <p className={styles.notice}>
          Your document is held in this server&apos;s memory only: not saved, not logged, and forgotten within an hour
          (sooner if the free server sleeps). If you ask the Assistant about it, the passages used are sent to the model
          provider (Groq). Please don&apos;t send confidential material. Markdown, PDF or HTML,
          up to 5 MB for a file and 2 MB for a link, 50 PDF pages and 300,000 characters of text. A link is fetched by
          this server, so it must be a public page that needs no sign-in.
        </p>
      </header>

      <form onSubmit={onUpload} className={styles.upload}>
        <label htmlFor="lab-file" className={styles.fieldLabel}>
          Document
        </label>
        <input id="lab-file" type="file" accept={ACCEPT} onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        <button type="submit" disabled={!file || busy !== null}>
          {busy === "upload" ? "Uploading…" : "Upload"}
        </button>
      </form>
      <form onSubmit={onLink} className={styles.upload}>
        <label htmlFor="lab-url" className={styles.fieldLabel}>
          Or a link
        </label>
        <input
          id="lab-url"
          type="url"
          className={styles.link}
          value={link}
          maxLength={MAX_URL_CHARS}
          placeholder="https://fastapi.tiangolo.com/tutorial/cors/"
          onChange={(e) => setLink(e.target.value)}
        />
        <button type="submit" disabled={!link.trim() || busy !== null}>
          {busy === "upload" ? "Loading…" : "Fetch"}
        </button>
      </form>
      {busy === "upload" && (
        <p className={styles.hint}>If the free server is asleep, the first request can take about a minute.</p>
      )}
      {error && (
        <p className={styles.error} role="alert">
          {error}
        </p>
      )}

      {doc && (
        <section className={styles.step}>
          <h2>1. Load</h2>
          <p className={styles.facts}>
            <span>
              loader <b>{doc.loader}</b>
            </span>
            <span>
              title <b>{doc.title || "(none)"}</b>
            </span>
            <span>
              <b>{doc.chars.toLocaleString()}</b> characters
            </span>
            <span>
              <b>{doc.sections.length}</b> sections
            </span>
          </p>
          {doc.warnings.length > 0 && <p className={styles.warn}>Warnings: {doc.warnings.join("; ")}</p>}
          <p>
            <Link href="/" onClick={() => attachment.set({ id: doc.id, name })}>
              Ask about this document in the Assistant
            </Link>
          </p>
          <details>
            <summary>Sections</summary>
            <ol className={styles.sections}>
              {doc.sections.slice(0, SECTIONS_SHOWN).map((s, i) => (
                <li key={i} style={{ paddingLeft: `${Math.max(0, s.level - 1) * 14}px` }}>
                  {s.heading_path.at(-1) || "(before the first heading)"}
                  {s.page !== null && <span className={styles.muted}> · page {s.page}</span>}
                  <span className={styles.muted}> · {s.chars.toLocaleString()} chars</span>
                </li>
              ))}
            </ol>
            {doc.sections.length > SECTIONS_SHOWN && (
              <p className={styles.muted}>…and {doc.sections.length - SECTIONS_SHOWN} more.</p>
            )}
          </details>
          <details>
            <summary>Dropped while loading ({doc.dropped.length})</summary>
            {doc.dropped.length === 0 ? (
              <p className={styles.muted}>Nothing was dropped.</p>
            ) : (
              <ul>
                {doc.dropped.slice(0, 40).map((d, i) => (
                  <li key={i}>{d}</li>
                ))}
              </ul>
            )}
          </details>
          <details>
            <summary>Extracted text</summary>
            <pre className={styles.text}>{doc.text.slice(0, TEXT_PREVIEW_CHARS)}</pre>
            {doc.chars > TEXT_PREVIEW_CHARS && (
              <p className={styles.muted}>Showing the first {TEXT_PREVIEW_CHARS.toLocaleString()} characters.</p>
            )}
          </details>
        </section>
      )}

      {doc && (
        <section className={styles.step}>
          <h2>2. Chunk</h2>
          <form
            className={styles.controls}
            onSubmit={(e) => {
              e.preventDefault();
              applyChunking(doc.id, params);
            }}
          >
            <label>
              strategy{" "}
              <select
                value={params.strategy}
                onChange={(e) => {
                  const strategy = e.target.value as Strategy;
                  setParams({ ...params, strategy, overlap: strategy === "heading" ? 0 : params.overlap });
                }}
              >
                <option value="heading">heading-aware</option>
                <option value="fixed">fixed size</option>
                <option value="recursive">recursive</option>
              </select>
            </label>
            <label>
              size (tokens){" "}
              <input
                type="number"
                min={16}
                max={4096}
                value={params.size}
                onChange={(e) => setParams({ ...params, size: Number(e.target.value) })}
              />
            </label>
            <label>
              overlap{" "}
              <input
                type="number"
                min={0}
                value={params.overlap}
                disabled={params.strategy === "heading"}
                onChange={(e) => setParams({ ...params, overlap: Number(e.target.value) })}
              />
            </label>
            <button type="submit" disabled={busy !== null}>
              {busy === "chunk" ? "Chunking…" : "Apply"}
            </button>
            {changed && <span className={styles.muted}>not applied yet</span>}
          </form>
          <p className={styles.muted}>
            Heading-aware packs whole blocks of one section and never crosses a heading. Fixed cuts windows of the same
            size anywhere. Recursive splits on paragraphs, then sentences, then words.
          </p>

          {stats && (
            <p className={styles.facts}>
              <span>
                <b>{stats.count}</b> chunks
              </span>
              <span>
                tokens <b>{stats.tokens_min}</b> / <b>{stats.tokens_median}</b> / <b>{stats.tokens_max}</b> (min /
                median / max)
              </span>
              <span>
                coverage <b>{Math.round(stats.coverage * 100)}%</b>
              </span>
              <span>
                overlap ratio <b>{stats.overlap_ratio.toFixed(2)}</b>
              </span>
              <span>
                crossing a section <b>{stats.cross_section}</b>
              </span>
              <span>
                code blocks cut <b>{stats.split_code_blocks ?? "n/a"}</b>
              </span>
              <span>
                tables cut <b>{stats.split_tables ?? "n/a"}</b>
              </span>
            </p>
          )}
          {chunking && (
            <>
              <ol className={styles.cards}>
                {chunking.chunks.slice(0, shown).map((c) => (
                  <li key={c.n} className={styles.card}>
                    <p className={styles.cardHead}>
                      #{c.n} · {c.tokens} tokens{c.heading && ` · ${c.heading}`}
                    </p>
                    <pre className={styles.cardText}>{c.text}</pre>
                  </li>
                ))}
              </ol>
              {chunking.chunks.length > shown && (
                <button type="button" className={styles.more} onClick={() => setShown(shown + CARDS_STEP)}>
                  Show {Math.min(CARDS_STEP, chunking.chunks.length - shown)} more (
                  {(chunking.chunks.length - shown).toLocaleString()} not shown yet)
                </button>
              )}
            </>
          )}
        </section>
      )}

      {doc && chunking && (
        <section className={styles.step}>
          <h2>3. Retrieve</h2>
          <form onSubmit={onSearch} className={styles.controls}>
            <label htmlFor="lab-question" className={styles.visuallyHidden}>
              Question
            </label>
            <input
              id="lab-question"
              className={styles.question}
              value={question}
              maxLength={500}
              placeholder="Ask something the document answers"
              onChange={(e) => setQuestion(e.target.value)}
            />
            <button type="submit" disabled={!question.trim() || busy !== null}>
              {busy === "search" ? "Searching…" : "Search"}
            </button>
          </form>
          <p className={styles.muted}>
            Method: BM25 over the chunks above (top 5). Dense retrieval (bge-small) runs on the main demo but not in the
            live Lab yet: embedding a whole upload on the free server&apos;s CPU is too slow.
          </p>
          {hits !== null && hits.length === 0 && (
            <p className={styles.muted}>No chunk shares a searchable word with the question.</p>
          )}
          {hits !== null && hits.length > 0 && (
            <ol className={styles.cards}>
              {hits.map((h) => {
                const c = chunking.chunks[h.n - 1];
                return (
                  <li key={h.n} className={styles.hit}>
                    <p className={styles.cardHead}>
                      rank {h.rank} · score {h.score < 0.01 ? "under 0.01" : h.score.toFixed(2)} · chunk #{h.n}
                      {c?.heading && ` · ${c.heading}`}
                    </p>
                    <pre className={styles.cardText}>{c?.text}</pre>
                  </li>
                );
              })}
            </ol>
          )}
        </section>
      )}
    </main>
  );
}
